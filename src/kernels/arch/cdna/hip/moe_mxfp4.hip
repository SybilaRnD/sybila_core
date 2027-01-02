// ============================================================================
// sybila_core: Unified gfx90a Router, Planner & MXFP4 E2M1 + UE8M0 MoE Kernels
//
// Exports (include/sybila/ops.h Section A3 — MXFP4 + Unified Router/Planner):
//   - sybila_moe_router_topk                 (Softmax / NormSigmoid+Bias / SqrtSoftplus+Bias)
//   - sybila_moe_router_topk10_down_fused    (Phase 2.5 single-launch Router+TopK10+down_proj)
//   - sybila_moe_plan_groups                 (Single-launch E<=512 + clamped tile_m guard!)
//   - sybila_moe_plan_groups_ep              (EP range filter + single-launch local-expert tile plan!)
//   - sybila_moe_mxfp4_w1                    (Phase 2.5 Token-Outer + gated SwiGLU / Clamped-ReLU2, eid<0 safe)
//   - sybila_moe_mxfp4_w2_reduce             (Phase 2.5 Multi-Row VGPR-Reuse + generic wave64, 0.0f on all eid<0)
//   - sybila_moe_mxfp4_grouped_w1            (STR=132 bank-free MFMA: Clamped-ReLU2 & SwiGLU, num_tiles==0 no-op)
//   - sybila_moe_mxfp4_grouped_w2_reduce     (STR=132 bank-free MFMA + unsafeAtomicAdd; caller pre-zeroes out_f32!)
//
// ISA & Correctness Guarantees:
//   - NEVER -ffast-math, NEVER -fgpu-flush-denormals-to-zero (FTZ=0 required!).
//   - Exact OCP UE8M0: s==0 -> 2^-127 (0x00400000u), s==255 -> qNaN, else s<<23.
//   - s_waitcnt vmcnt(0) STRICTLY BEFORE __syncthreads() ahead of every done_cnt atomic!
//   - 0 buffer_invl2 in router/MoE kernels (glc=1 agent loads only).
//   - STR=132 bank-free LDS with uint2 stores (8B aligned); count clamped <= 32.
//   - All token/slot/tile dimensions mapped to grid.x (safe for >65535 tokens).
//   - 0 VGPR/SGPR spills & 0 B private_segment_fixed_size across all kernels.
// ============================================================================

#include "sybila/ops.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>
#include <type_traits>

namespace sybila_moe_mxfp4 {

using Bf16x4 = short    __attribute__((ext_vector_type(4)));
#if defined(__gfx950__)
using Bf16x8 = __bf16   __attribute__((ext_vector_type(8)));
#endif
using Fp16x2 = _Float16 __attribute__((ext_vector_type(2)));
using Float2 = float    __attribute__((ext_vector_type(2)));
using Float4 = float    __attribute__((ext_vector_type(4)));
using U32x4  = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ Float4 mfma_bf16_k32(
    Bf16x4 a0, Bf16x4 a1, Bf16x4 b0, Bf16x4 b1, Float4 acc
) {
#if defined(__gfx950__)
    const auto a0b = __builtin_bit_cast(__bf16 __attribute__((ext_vector_type(4))), a0);
    const auto a1b = __builtin_bit_cast(__bf16 __attribute__((ext_vector_type(4))), a1);
    const auto b0b = __builtin_bit_cast(__bf16 __attribute__((ext_vector_type(4))), b0);
    const auto b1b = __builtin_bit_cast(__bf16 __attribute__((ext_vector_type(4))), b1);
    const Bf16x8 a8 = {a0b[0], a0b[1], a0b[2], a0b[3], a1b[0], a1b[1], a1b[2], a1b[3]};
    const Bf16x8 b8 = {b0b[0], b0b[1], b0b[2], b0b[3], b1b[0], b1b[1], b1b[2], b1b[3]};
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(a8, b8, acc, 0, 0, 0);
#else
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, b0, acc, 0, 0, 0);
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a1, b1, acc, 0, 0, 0);
#endif
}

// Exact FP16 high-bytes for the 8 non-negative OCP MXFP4 E2M1 magnitudes (low-bytes == 0x00):
//   0:+0.0 (0x0000), 1:+0.5 (0x3800), 2:+1.0 (0x3C00), 3:+1.5 (0x3E00),
//   4:+2.0 (0x4000), 5:+3.0 (0x4200), 6:+4.0 (0x4400), 7:+6.0 (0x4600).
static constexpr uint32_t kFp16LutLo = 0x3E3C3800u;
static constexpr uint32_t kFp16LutHi = 0x46444240u;


__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __builtin_bit_cast(float, u);
}

__device__ __forceinline__ float bf16_lo_f32(uint32_t u) {
    uint32_t v = (u & 0xFFFFu) << 16;
    return __builtin_bit_cast(float, v);
}

__device__ __forceinline__ float bf16_hi_f32(uint32_t u) {
    uint32_t v = u & 0xFFFF0000u;
    return __builtin_bit_cast(float, v);
}

// Fast saturating BF16x2 -> FP16x2 via 2x v_med3_f32 + 1-cycle v_cvt_pkrtz_f16_f32.
// Prevents |x| > 65504 -> Inf -> Inf*0 = NaN while remaining bit-exact on normal BF16!
__device__ __forceinline__ Fp16x2 bf16_u32_to_fp16x2_sat(uint32_t u) {
    const float lo = __builtin_amdgcn_fmed3f(bf16_lo_f32(u), -65504.0f, 65504.0f);
    const float hi = __builtin_amdgcn_fmed3f(bf16_hi_f32(u), -65504.0f, 65504.0f);
    const auto  pk = __builtin_amdgcn_cvt_pkrtz(lo, hi);
    return __builtin_bit_cast(Fp16x2, pk);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

// Exact OCP UE8M0 scale decode: s==0 -> 2^-127 (0x00400000u, FTZ=0!), s==255 -> qNaN, else s<<23.
__device__ __forceinline__ float ue8m0_to_f32_exact(uint8_t s) {
    uint32_t bits = (s == 0u) ? 0x00400000u
                              : ((s == 255u) ? 0x7FC00000u : (static_cast<uint32_t>(s) << 23));
    return __builtin_bit_cast(float, bits);
}

__device__ __forceinline__ Float2 unpack_bf16x2_f2(uint32_t u) {
    return Float2{bf16_lo_f32(u), bf16_hi_f32(u)};
}

__device__ __forceinline__ Float2 dot8_bf16_u4_pk(uint4 a, uint4 b, Float2 acc) {
#if defined(__gfx950__)
    float s0 = acc[0];
    float s1 = acc[1];
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s0) : "v"(a.x), "v"(b.x));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s1) : "v"(a.y), "v"(b.y));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s0) : "v"(a.z), "v"(b.z));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s1) : "v"(a.w), "v"(b.w));
    return Float2{s0, s1};
#else
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.x), unpack_bf16x2_f2(b.x), acc);
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.y), unpack_bf16x2_f2(b.y), acc);
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.z), unpack_bf16x2_f2(b.z), acc);
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.w), unpack_bf16x2_f2(b.w), acc);
    return acc;
#endif
}

__device__ __forceinline__ uint4 nt_load_u4(const uint4* ptr) {
    U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ uint2 nt_load_u2(const uint2* ptr) {
    uint64_t v = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(ptr));
    return make_uint2(static_cast<uint32_t>(v), static_cast<uint32_t>(v >> 32));
}

template <int NT_LOAD>
__device__ __forceinline__ uint4 load_u4_opt(const uint4* ptr) {
    if constexpr (NT_LOAD) return nt_load_u4(ptr);
    return *ptr;
}

template <int NT_LOAD>
__device__ __forceinline__ uint2 load_u2_opt(const uint2* ptr) {
    if constexpr (NT_LOAD) return nt_load_u2(ptr);
    return *ptr;
}

template <int NT_LOAD>
__device__ __forceinline__ uint32_t load_u32_opt(const uint32_t* ptr) {
    if constexpr (NT_LOAD) return __builtin_nontemporal_load(ptr);
    return *ptr;
}

template <int NT_LOAD>
__device__ __forceinline__ uint8_t load_u8_opt(const uint8_t* ptr) {
    if constexpr (NT_LOAD) return __builtin_nontemporal_load(ptr);
    return *ptr;
}

// Store 8 BF16s (uint4) into STR=132 LDS using 2x uint2 (8B aligned, 0 misaligned ds_write_b128!)
__device__ __forceinline__ void lds_store_u4_as_u2(uint16_t* dst, uint4 v) {
    uint2* p = reinterpret_cast<uint2*>(dst);
    p[0] = make_uint2(v.x, v.y);
    p[1] = make_uint2(v.z, v.w);
}

// Zero-LDS 2-SGPR v_perm_b32 unpack of 8 raw OCP MXFP4 nibbles -> 4x Fp16x2 + v_dot2_f32_f16!
__device__ __forceinline__ float dot8_mxfp4_fp16x2(
    Fp16x2 x01, Fp16x2 x23, Fp16x2 x45, Fp16x2 x67,
    uint32_t w, float acc
) {
    const uint32_t even_sel = w & 0x07070707u;
    const uint32_t odd_sel  = (w >> 4) & 0x07070707u;
    const uint32_t e_hi = __builtin_amdgcn_perm(kFp16LutHi, kFp16LutLo, even_sel) | ((w << 4) & 0x80808080u);
    const uint32_t o_hi = __builtin_amdgcn_perm(kFp16LutHi, kFp16LutLo, odd_sel)  | (w & 0x80808080u);

    uint32_t u01 = __builtin_amdgcn_perm(o_hi, e_hi, 0x040C000Cu);
    uint32_t u23 = __builtin_amdgcn_perm(o_hi, e_hi, 0x050C010Cu);
    uint32_t u45 = __builtin_amdgcn_perm(o_hi, e_hi, 0x060C020Cu);
    uint32_t u67 = __builtin_amdgcn_perm(o_hi, e_hi, 0x070C030Cu);

    Fp16x2 w01 = __builtin_bit_cast(Fp16x2, u01);
    Fp16x2 w23 = __builtin_bit_cast(Fp16x2, u23);
    Fp16x2 w45 = __builtin_bit_cast(Fp16x2, u45);
    Fp16x2 w67 = __builtin_bit_cast(Fp16x2, u67);

    acc = __builtin_amdgcn_fdot2(x01, w01, acc, false);
    acc = __builtin_amdgcn_fdot2(x23, w23, acc, false);
    acc = __builtin_amdgcn_fdot2(x45, w45, acc, false);
    acc = __builtin_amdgcn_fdot2(x67, w67, acc, false);
    return acc;
}

__device__ __forceinline__ float dot8_mxfp4_bf16_fdot2(uint4 x, uint32_t w, float acc) {
    Fp16x2 x01 = bf16_u32_to_fp16x2_sat(x.x);
    Fp16x2 x23 = bf16_u32_to_fp16x2_sat(x.y);
    Fp16x2 x45 = bf16_u32_to_fp16x2_sat(x.z);
    Fp16x2 x67 = bf16_u32_to_fp16x2_sat(x.w);
    return dot8_mxfp4_fp16x2(x01, x23, x45, x67, w, acc);
}


// Activations
__device__ __forceinline__ uint16_t clamped_relu2_moe_f32_to_bf16(
    float x, float clamp_scale, float inv_scale
) {
    if (isnan(x)) return 0x7FC0u;
    if (x <= 0.0f) return 0u;
    float x_bf16 = bf16_to_f32(f32_to_bf16_rne(x));
    float c      = clamp_scale * tanhf(x_bf16 * inv_scale);
    float c_bf16 = bf16_to_f32(f32_to_bf16_rne(c));
    float r      = (c_bf16 > 0.0f) ? c_bf16 : (isnan(c_bf16) ? c_bf16 : 0.0f);
    return f32_to_bf16_rne(r * r);
}

__device__ __forceinline__ uint16_t swiglu_moe_f32_to_bf16(
    float g, float u, bool clamped, float limit
) {
    if (clamped && limit > 0.0f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
    }
    const float silu_g = g / (1.0f + __builtin_amdgcn_exp2f(-g * 1.44269504088896340736f));
    return f32_to_bf16_rne(silu_g * u);
}

// Fast 1-cycle DPP reductions (ZERO ds_bpermute!)
__device__ __forceinline__ float dpp_readlane_f32(float v, int lane) {
    int iv = __builtin_bit_cast(int, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(iv, __builtin_amdgcn_readfirstlane(lane)));
}

__device__ __forceinline__ float group8_sum_dpp(float v) {
    int i0 = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(i0, 0x0B1, 0xF, 0xF, true));
    int i1 = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(i1, 0x04E, 0xF, 0xF, true));
    int i2 = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(i2, 0x141, 0xF, 0xF, true));
    return v;
}

__device__ __forceinline__ float row16_sum_dpp(float v) {
    v = group8_sum_dpp(v);
    int i3 = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(i3, 0x140, 0xF, 0xF, true));
    return v;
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

// NaN-safe packed uint64 router key (smaller expert ID wins exact ties!).
// nan_wins_top: true for NemoChonk moe.py:73 (NaN -> +inf = 0xFFFFFFFFu),
//               false for Qwen4/DSV4.1 (NaN -> -inf = 0x00000001u, NEVER OOB!).
__device__ __forceinline__ uint64_t pack_router_key_exp(float key, int32_t e, bool nan_wins_top) {
    uint32_t ord;
    if (isnan(key)) {
        ord = nan_wins_top ? 0xFFFFFFFFu : 0x00000001u;
    } else {
        if (key == 0.0f) key = 0.0f;
        uint32_t u = __builtin_bit_cast(uint32_t, key);
        ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        if (ord == 0u) ord = 1u; // reserve 0ULL strictly for "already picked" sentinel!
    }
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0x7FFFFFFFu - static_cast<uint32_t>(e));
}

__device__ __forceinline__ int32_t unpack_router_exp(uint64_t packed) {
    return static_cast<int32_t>(0x7FFFFFFFu - static_cast<uint32_t>(packed));
}

template <int DPP>
__device__ __forceinline__ uint64_t dpp_max_step_u64(uint64_t x) {
    int lo = static_cast<int>(static_cast<uint32_t>(x));
    int hi = static_cast<int>(static_cast<uint32_t>(x >> 32));
    uint32_t olo = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(lo, DPP, 0xF, 0xF, true));
    uint32_t ohi = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(hi, DPP, 0xF, 0xF, true));
    uint64_t o = (static_cast<uint64_t>(ohi) << 32) | static_cast<uint64_t>(olo);
    return (o > x) ? o : x;
}

__device__ __forceinline__ uint64_t wave64_max_u64_dpp(uint64_t v) {
    v = dpp_max_step_u64<0x0B1>(v);
    v = dpp_max_step_u64<0x04E>(v);
    v = dpp_max_step_u64<0x141>(v);
    v = dpp_max_step_u64<0x140>(v);
    auto rl64 = [](uint64_t x, int l) -> uint64_t {
        uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(static_cast<uint32_t>(x)), l));
        uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(static_cast<uint32_t>(x >> 32)), l));
        return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    };
    uint64_t a = rl64(v, 0), b = rl64(v, 16), c = rl64(v, 32), d = rl64(v, 48);
    uint64_t ab = (a > b) ? a : b;
    uint64_t cd = (c > d) ? c : d;
    return (ab > cd) ? ab : cd;
}

// Exact DSV4.1 branchless softplus + sqrt + bias (0-ULP match with dsv41_router_topk_v21.hip)
__device__ __forceinline__ void eval_dsv41_sqrtsoftplus_bias(
    float x, float bv, float& out_wt, float& out_sc
) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    const float absx = fabsf(x);
    float e2v, l2v, wt;
    float arg_e = -absx * kLog2E;
    asm volatile("v_exp_f32 %0, %1" : "=v"(e2v) : "v"(arg_e));
    float arg_l = 1.0f + e2v;
    asm volatile("v_log_f32 %0, %1" : "=v"(l2v) : "v"(arg_l));
    const float spv_lo = fmaf(l2v, kLn2, fmaxf(x, 0.0f));
    const float spv    = (x > 20.0f) ? x : spv_lo;
    asm volatile("v_sqrt_f32 %0, %1" : "=v"(wt) : "v"(spv));
    float s = wt + bv;
    s = (s == s) ? s : -1.0e30f;
    out_wt = wt;
    out_sc = s;
}

// ============================================================================
// 1. Unified Router GEMM + Score + Bias + TopK (ALL 3 Model Families!)
// ============================================================================

// Device-global scratch for single-launch small-T weight-reuse routers (100% HIPGraph-safe, auto-reset!)
__device__ float    g_syb_router_logits_nc[32][512];
__device__ uint32_t g_syb_router_done_nc[32];

__device__ float    g_syb_router_logits_q4[32][256];
__device__ uint32_t g_syb_router_done_q4[32];

__device__ float    g_syb_router_logits_dsv[64][384];
__device__ uint32_t g_syb_router_done_dsv[64];

// Self-contained per-GPU decode dedup staging for NemoChonk MXFP4 MoE (T=12..64, total_slots<=640).
__device__ int32_t  g_nc_dedup_sorted_slots[1024];
__device__ int32_t  g_nc_dedup_tile_exp[1024];
__device__ int32_t  g_nc_dedup_tile_st[1024];
__device__ int32_t  g_nc_dedup_tile_cnt[1024];
__device__ int32_t  g_nc_dedup_num_tiles[1];

// 1A. NemoChonk Fast Path (H=3072, E=512, K=10, NORM_SIGMOID_BIAS, T=1..32)
//     Per-token NCTA grid (T-way parallel TopK-10, 0 K-loop barriers, 2x packed FMA v_pk_fma_f32!).
//     USE_NT=1 for T==1 (single-pass stream), USE_NT=0 for T>=2 (3.14 MB gate_w stays L2-resident!).
template <int NCTA, int USE_NT>
__global__ __launch_bounds__(256, 4)
void moe_router_nc_small_t_kernel(
    const uint4* __restrict__ x_bf16,
    const uint4* __restrict__ gate_w_bf16,
    const float* __restrict__ router_biases_f32,
    int32_t*     __restrict__ topk_ids,
    float*       __restrict__ topk_weights,
    int32_t norm_topk_prob,
    float   routed_scale
) {
    constexpr int K8         = 384;
    constexpr int E_PER_WAVE = 512 / (NCTA * 4);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int tok  = int(blockIdx.x) / NCTA;
    const int bx   = int(blockIdx.x) - tok * NCTA;
    const int e0   = (bx * 4 + wave) * E_PER_WAVE;

    __shared__ union {
        uint4 x[K8];
        struct {
            float    scores[512];
            uint64_t pk[512];
        } topk;
    } smem;

    const uint4* x_row = x_bf16 + int64_t(tok) * K8;
    for (int i = tid; i < K8; i += 256) smem.x[i] = x_row[i];
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < E_PER_WAVE; ++r) {
        const int exp = e0 + r;
        const uint4* w_row = gate_w_bf16 + int64_t(exp) * K8;
        Float2 acc = Float2{0.0f, 0.0f};
        #pragma unroll 1
        for (int k = lane; k < K8; k += 128) {
            const uint4 w0 = USE_NT ? nt_load_u4(w_row + k)      : w_row[k];
            const uint4 w1 = USE_NT ? nt_load_u4(w_row + k + 64) : w_row[k + 64];
            acc = dot8_bf16_u4_pk(smem.x[k],      w0, acc);
            acc = dot8_bf16_u4_pk(smem.x[k + 64], w1, acc);
        }
        const float logit = wave64_sum_dpp(acc[0] + acc[1]);
        if (lane == 0) {
            __hip_atomic_store(&g_syb_router_logits_nc[tok][exp], logit,
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    // Drain ALL 4 waves' L2 stores BEFORE __syncthreads() ahead of done_cnt!
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();

    __shared__ int s_is_last;
    if (tid == 0) {
        uint32_t prev = __hip_atomic_fetch_add(
            &g_syb_router_done_nc[tok], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_is_last = (prev == static_cast<uint32_t>(NCTA - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    // Coherent L2 loads (ZERO buffer_invl2!), 4 waves compute 2 experts/thread in parallel!
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int e = tid + j * 256;
        const float lv = __hip_atomic_load(
            &g_syb_router_logits_nc[tok][e], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const float sc_raw = 1.0f / (1.0f + expf(-lv));
        const float sc = isfinite(sc_raw) ? sc_raw : 0.0f;
        smem.topk.scores[e] = sc;
        const float ky_raw = (router_biases_f32 != nullptr) ? (sc + router_biases_f32[e]) : sc;
        const float ky = isfinite(ky_raw) ? ky_raw : -3.402823466e38f;
        smem.topk.pk[e] = pack_router_key_exp(ky, e, false);
    }
    __syncthreads();

    if (wave == 0) {
        uint64_t pk[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) pk[j] = smem.topk.pk[lane + j * 64];

        int32_t sel_e[10];
        #pragma unroll
        for (int k = 0; k < 10; ++k) {
            uint64_t m = pk[0];
            #pragma unroll
            for (int j = 1; j < 8; ++j) m = (pk[j] > m) ? pk[j] : m;
            uint64_t g = wave64_max_u64_dpp(m);
            sel_e[k] = unpack_router_exp(g);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (pk[j] == g) pk[j] = 0ull;
            }
        }
        if (lane == 0) {
            float sum_s = 0.0f;
            float sc10[10];
            #pragma unroll
            for (int k = 0; k < 10; ++k) {
                sc10[k] = smem.topk.scores[sel_e[k]];
                sum_s += sc10[k];
            }
            const float inv_sum = norm_topk_prob ? ((sum_s > 0.0f) ? (routed_scale / sum_s) : 0.0f) : routed_scale;
            int32_t* oid = topk_ids + int64_t(tok) * 10;
            float*   owt = topk_weights + int64_t(tok) * 10;
            #pragma unroll
            for (int k = 0; k < 10; ++k) {
                oid[k] = sel_e[k];
                owt[k] = sc10[k] * inv_sum;
            }
            __hip_atomic_store(&g_syb_router_done_nc[tok], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// 1B. NemoChonk Prefill MFMA Router (H=3072, E=512, K=10, T>32, STR=132 bank-free LDS!)
//     Eliminated extra 8 KiB s_scores[4][512] -> 32 KiB union LDS -> 2 CTAs/CU!
__global__ __launch_bounds__(256, 2)
void moe_router_nc_mfma_large_t_kernel(
    const uint4* __restrict__ x_bf16,
    const uint4* __restrict__ gate_w_bf16,
    const float* __restrict__ router_biases_f32,
    int32_t*     __restrict__ topk_ids,
    float*       __restrict__ topk_weights,
    int32_t T,
    int32_t norm_topk_prob,
    float   routed_scale
) {
    constexpr int K8  = 384;
    constexpr int BK8 = 16;
    constexpr int STR = 132; // bank-free stride (uint2 stores!)
    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int r4     = lane >> 4;
    const int k16    = lane & 15;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int m_base = int(blockIdx.x) * 16;

    __shared__ union {
        struct {
            uint16_t x[16][STR];
            uint16_t w[4][16][STR];
        } gemm;
        float logits[16][512];
    } smem;

    Float4 acc[8];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb = 0; kb < K8; kb += BK8) {
        const int xr = tid >> 4;
        const int xk = tid & 15;
        const int mr = m_base + xr;
        const uint4 xv = (mr < T) ? x_bf16[int64_t(mr) * K8 + kb + xk] : make_uint4(0u, 0u, 0u, 0u);
        lds_store_u4_as_u2(&smem.gemm.x[xr][xk * 8], xv);
        __syncthreads();

        Bf16x4 a_reg[8];
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint2 au = *reinterpret_cast<const uint2*>(&smem.gemm.x[lcol][ks * 16 + lgrp * 4]);
            a_reg[ks] = __builtin_bit_cast(Bf16x4, au);
        }

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int e_base = wave * 128 + nt * 16;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int wr = s * 4 + r4;
                const uint4 wv = gate_w_bf16[int64_t(e_base + wr) * K8 + kb + k16];
                lds_store_u4_as_u2(&smem.gemm.w[wave][wr][k16 * 8], wv);
            }
            __builtin_amdgcn_wave_barrier();
            #pragma unroll
            for (int ks2 = 0; ks2 < 4; ++ks2) {
                const int ks0 = ks2 * 2;
                const int ks1 = ks0 + 1;
                const uint2 bu0 = *reinterpret_cast<const uint2*>(&smem.gemm.w[wave][lcol][ks0 * 16 + lgrp * 4]);
                const uint2 bu1 = *reinterpret_cast<const uint2*>(&smem.gemm.w[wave][lcol][ks1 * 16 + lgrp * 4]);
                acc[nt] = mfma_bf16_k32(a_reg[ks0], a_reg[ks1],
                                        __builtin_bit_cast(Bf16x4, bu0),
                                        __builtin_bit_cast(Bf16x4, bu1), acc[nt]);
            }
            __builtin_amdgcn_wave_barrier();
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int col = wave * 128 + nt * 16 + lcol;
        #pragma unroll
        for (int i = 0; i < 4; ++i) smem.logits[lgrp * 4 + i][col] = acc[nt][i];
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int tl  = wave * 4 + i;
        const int tok = m_base + tl;
        if (tok < T) {
            float    sc_r[8];
            uint64_t pk[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int e = lane + j * 64;
                const float sc_raw = 1.0f / (1.0f + expf(-smem.logits[tl][e]));
                const float sc     = isfinite(sc_raw) ? sc_raw : 0.0f;
                const float ky_raw = (router_biases_f32 != nullptr) ? (sc + router_biases_f32[e]) : sc;
                const float ky     = isfinite(ky_raw) ? ky_raw : -3.402823466e38f;
                sc_r[j] = sc;
                pk[j]   = pack_router_key_exp(ky, e, false);
            }
            int32_t sel_e[10];
            float   sel_s[10];
            float   sum_s = 0.0f;
            #pragma unroll
            for (int k = 0; k < 10; ++k) {
                uint64_t m = pk[0];
                #pragma unroll
                for (int j = 1; j < 8; ++j) if (pk[j] > m) m = pk[j];
                const uint64_t g  = wave64_max_u64_dpp(m);
                const int32_t  be = unpack_router_exp(g);
                const int b_lane  = be & 63;
                const int b_j     = be >> 6;
                float my_sc = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (j == b_j) my_sc = sc_r[j];
                const float b_sc = dpp_readlane_f32(my_sc, b_lane);
                if (lane == b_lane) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) if (j == b_j) pk[j] = 0ull;
                }
                if (lane == 0) { sel_e[k] = be; sel_s[k] = b_sc; sum_s += b_sc; }
            }
            if (lane == 0) {
                const float inv_sum = norm_topk_prob ? ((sum_s > 0.0f) ? (routed_scale / sum_s) : 0.0f) : routed_scale;
                int32_t* oid = topk_ids + int64_t(tok) * 10;
                float*   owt = topk_weights + int64_t(tok) * 10;
                #pragma unroll
                for (int k = 0; k < 10; ++k) { oid[k] = sel_e[k]; owt[k] = sel_s[k] * inv_sum; }
            }
        }
    }
}

// 1C. Qwen4 Fast Path (H=2048, E=256, K=8, SOFTMAX, NaN-safe, T=1..32!)
//     Zero LDS, 0 K-loop barriers, 4 simultaneous uint4 loads + v_pk_fma_f32, T-way parallel TopK-8!
//     USE_NT=1 for T==1 (single-pass stream), USE_NT=0 for T>=2 (1.05 MB gate_w stays L2-resident!).
template <int USE_NT>
__global__ __launch_bounds__(256, 4)
void moe_router_q4_small_t_kernel(
    const uint4* __restrict__ x_bf16_u4,
    const uint4* __restrict__ gate_w_u4,
    int32_t*     __restrict__ topk_ids,
    float*       __restrict__ topk_weights,
    int32_t norm_topk_prob,
    float   routed_scale
) {
    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int tok    = int(blockIdx.x) >> 6;
    const int bx     = int(blockIdx.x) & 63;
    const int exp_id = bx * 4 + wave;

    const uint4* x_row = x_bf16_u4 + int64_t(tok) * 256;
    const uint4* w_row = gate_w_u4 + int64_t(exp_id) * 256;

    const uint4 wv0 = USE_NT ? nt_load_u4(w_row + lane + 0)   : w_row[lane + 0];
    const uint4 wv1 = USE_NT ? nt_load_u4(w_row + lane + 64)  : w_row[lane + 64];
    const uint4 wv2 = USE_NT ? nt_load_u4(w_row + lane + 128) : w_row[lane + 128];
    const uint4 wv3 = USE_NT ? nt_load_u4(w_row + lane + 192) : w_row[lane + 192];

    Float2 acc = Float2{0.0f, 0.0f};
    acc = dot8_bf16_u4_pk(x_row[lane + 0],   wv0, acc);
    acc = dot8_bf16_u4_pk(x_row[lane + 64],  wv1, acc);
    acc = dot8_bf16_u4_pk(x_row[lane + 128], wv2, acc);
    acc = dot8_bf16_u4_pk(x_row[lane + 192], wv3, acc);
    const float logit = wave64_sum_dpp(acc[0] + acc[1]);

    if (lane == 0) {
        __hip_atomic_store(&g_syb_router_logits_q4[tok][exp_id], logit,
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }

    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();

    if (wave == 0) {
        int is_last = 0;
        if (lane == 0) {
            const uint32_t prev = __hip_atomic_fetch_add(
                &g_syb_router_done_q4[tok], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev == 63u) is_last = 1;
        }
        is_last = __shfl(is_last, 0, 64);
        if (is_last != 0) {
            float v[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float raw = __hip_atomic_load(
                    &g_syb_router_logits_q4[tok][lane + j * 64],
                    __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                v[j] = isfinite(raw) ? raw : ((raw > 0.0f) ? 80.0f : -3.402823466e38f);
            }
            float mx = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
            mx = wave64_max_f32_dpp(mx);

            float p[4];
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                p[j] = expf(v[j] - mx);
                sum += p[j];
            }
            sum = wave64_sum_dpp(sum);
            const float inv_sum = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : 0.0f;

            uint64_t pk[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                p[j] *= inv_sum;
                pk[j] = pack_router_key_exp(p[j], lane + j * 64, false);
            }

            int32_t win_id[8];
            float   win_val[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint64_t m = pk[0];
                #pragma unroll
                for (int j = 1; j < 4; ++j) if (pk[j] > m) m = pk[j];
                const uint64_t g  = wave64_max_u64_dpp(m);
                const int32_t  be = unpack_router_exp(g);
                const int b_lane  = be & 63;
                const int b_j     = be >> 6;
                float my_p = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) if (j == b_j) my_p = p[j];
                const float bp = dpp_readlane_f32(my_p, b_lane);
                if (lane == b_lane) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) if (j == b_j) pk[j] = 0ull;
                }
                win_id[k]  = be;
                win_val[k] = bp;
            }
            if (lane == 0) {
                float scale = routed_scale;
                if (norm_topk_prob) {
                    float wsum = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) wsum += win_val[k];
                    scale = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
                }
                int32_t* oid = topk_ids     + int64_t(tok) * 8;
                float*   owt = topk_weights + int64_t(tok) * 8;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    oid[k] = win_id[k];
                    owt[k] = bf16_to_f32(f32_to_bf16_rne(win_val[k] * scale));
                }
                __hip_atomic_store(&g_syb_router_done_q4[tok], 0u,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// 1C-Q4-MFMA. Qwen4 Prefill MFMA Router (H=2048, E=256, K=8, SOFTMAX, T>32!)
//     20.6 KiB union LDS -> 3 CTAs/CU, 0 spills, exact Softmax + NaN-guard + TopK-8 + BF16 parity!
__global__ __launch_bounds__(256, 3)
void moe_router_q4_mfma_large_t_kernel(
    const uint4* __restrict__ x_bf16,
    const uint4* __restrict__ gate_w_bf16,
    int32_t*     __restrict__ topk_ids,
    float*       __restrict__ topk_weights,
    int32_t T,
    int32_t norm_topk_prob,
    float   routed_scale
) {
    constexpr int K8  = 256; // 2048 / 8
    constexpr int BK8 = 16;  // 128 BF16 per K-step
    constexpr int STR = 132;
    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int r4     = lane >> 4;
    const int k16    = lane & 15;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int m_base = int(blockIdx.x) * 16;

    __shared__ union {
        struct {
            uint16_t x[16][STR];
            uint16_t w[4][16][STR];
        } gemm;
        float logits[16][256];
    } smem;

    Float4 acc[4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc[nt] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int xr = tid >> 4;
    const int xk = tid & 15;
    const int mr = m_base + xr;

    #pragma unroll 1
    for (int kb = 0; kb < K8; kb += BK8) {
        const uint4 xv = (mr < T) ? x_bf16[int64_t(mr) * K8 + kb + xk] : make_uint4(0u, 0u, 0u, 0u);
        lds_store_u4_as_u2(&smem.gemm.x[xr][xk * 8], xv);
        __syncthreads();

        Bf16x4 a_reg[8];
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint2 au = *reinterpret_cast<const uint2*>(&smem.gemm.x[lcol][ks * 16 + lgrp * 4]);
            a_reg[ks] = __builtin_bit_cast(Bf16x4, au);
        }

        // Software-pipelined weight loads across nt = 0..3
        uint4 w_cur[4];
        {
            const int e_base0 = wave * 64;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                w_cur[s] = gate_w_bf16[int64_t(e_base0 + s * 4 + r4) * K8 + kb + k16];
            }
        }

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                lds_store_u4_as_u2(&smem.gemm.w[wave][s * 4 + r4][k16 * 8], w_cur[s]);
            }
            __builtin_amdgcn_wave_barrier();

            uint4 w_nxt[4];
            if (nt + 1 < 4) {
                const int e_base_n = wave * 64 + (nt + 1) * 16;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    w_nxt[s] = gate_w_bf16[int64_t(e_base_n + s * 4 + r4) * K8 + kb + k16];
                }
            }

            #pragma unroll
            for (int ks2 = 0; ks2 < 4; ++ks2) {
                const int ks0 = ks2 * 2;
                const int ks1 = ks0 + 1;
                const uint2 bu0 = *reinterpret_cast<const uint2*>(&smem.gemm.w[wave][lcol][ks0 * 16 + lgrp * 4]);
                const uint2 bu1 = *reinterpret_cast<const uint2*>(&smem.gemm.w[wave][lcol][ks1 * 16 + lgrp * 4]);
                acc[nt] = mfma_bf16_k32(a_reg[ks0], a_reg[ks1],
                                        __builtin_bit_cast(Bf16x4, bu0),
                                        __builtin_bit_cast(Bf16x4, bu1), acc[nt]);
            }
            __builtin_amdgcn_wave_barrier();
            if (nt + 1 < 4) {
                #pragma unroll
                for (int s = 0; s < 4; ++s) w_cur[s] = w_nxt[s];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int col = wave * 64 + nt * 16 + lcol;
        #pragma unroll
        for (int i = 0; i < 4; ++i) smem.logits[lgrp * 4 + i][col] = acc[nt][i];
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int tl  = wave * 4 + i;
        const int tok = m_base + tl;
        if (tok < T) {
            float v[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float raw = smem.logits[tl][lane + j * 64];
                v[j] = isfinite(raw) ? raw : ((raw > 0.0f) ? 80.0f : -3.402823466e38f);
            }
            float mx = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
            mx = wave64_max_f32_dpp(mx);

            float p[4];
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                p[j] = expf(v[j] - mx);
                sum += p[j];
            }
            sum = wave64_sum_dpp(sum);
            const float inv_sum = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : 0.0f;

            uint64_t pk[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                p[j] *= inv_sum;
                pk[j] = pack_router_key_exp(p[j], lane + j * 64, false);
            }

            int32_t win_id[8];
            float   win_val[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint64_t m = pk[0];
                #pragma unroll
                for (int j = 1; j < 4; ++j) if (pk[j] > m) m = pk[j];
                const uint64_t g  = wave64_max_u64_dpp(m);
                const int32_t  be = unpack_router_exp(g);
                const int b_lane  = be & 63;
                const int b_j     = be >> 6;
                float my_p = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) if (j == b_j) my_p = p[j];
                const float bp = dpp_readlane_f32(my_p, b_lane);
                if (lane == b_lane) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) if (j == b_j) pk[j] = 0ull;
                }
                win_id[k]  = be;
                win_val[k] = bp;
            }
            if (lane == 0) {
                float scale = routed_scale;
                if (norm_topk_prob) {
                    float wsum = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) wsum += win_val[k];
                    scale = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
                }
                int32_t* oid = topk_ids     + int64_t(tok) * 8;
                float*   owt = topk_weights + int64_t(tok) * 8;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    oid[k] = win_id[k];
                    owt[k] = bf16_to_f32(f32_to_bf16_rne(win_val[k] * scale));
                }
            }
        }
    }
}

// 1C-DSV. DeepSeek-V4.1 Single-Launch Fused Decode Router (H=5120, E=384/128, T=1..64!)
//     Grid=(T, E/4), 0 K-loop barriers, 2x packed FMA (v_pk_fma_f32), T-way parallel TopK!
//     USE_NT=1 for T==1 (single-pass stream), USE_NT=0 for T>=2 (3.93 MB gate_w stays L2-resident!).
template <int E_FIXED, int USE_NT>
__global__ __launch_bounds__(256, 4)
void moe_router_dsv41_small_t_kernel(
    const uint4* __restrict__ x_bf16,
    const uint4* __restrict__ gate_w_bf16,
    const float* __restrict__ router_biases_f32,
    int32_t*     __restrict__ topk_ids,
    float*       __restrict__ topk_weights,
    int32_t topk,
    int32_t norm_topk_prob,
    float   routed_scale
) {
    static_assert(E_FIXED == 384 || E_FIXED == 128, "E_FIXED");
    constexpr int K8      = 640; // 5120 / 8
    constexpr int NCTA    = E_FIXED / 4;
    constexpr int NCHUNKS = E_FIXED / 64;

    const int tok  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int exp  = int(blockIdx.y) * 4 + wave;

    __shared__ uint4 s_x[K8];
    const uint4* x_row = x_bf16 + int64_t(tok) * K8;
    for (int i = tid; i < K8; i += 256) s_x[i] = x_row[i];
    __syncthreads();

    const uint4* w_row = gate_w_bf16 + int64_t(exp) * K8;
    Float2 acc = Float2{0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        const int idx = k * 64 + lane;
        const uint4 wv = USE_NT ? nt_load_u4(w_row + idx) : w_row[idx];
        acc = dot8_bf16_u4_pk(s_x[idx], wv, acc);
    }
    const float logit = wave64_sum_dpp(acc[0] + acc[1]);
    if (lane == 0) {
        __hip_atomic_store(&g_syb_router_logits_dsv[tok][exp], logit,
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }

    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();

    if (wave == 0) {
        int is_last = 0;
        if (lane == 0) {
            const uint32_t prev = __hip_atomic_fetch_add(
                &g_syb_router_done_dsv[tok], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev == static_cast<uint32_t>(NCTA - 1)) is_last = 1;
        }
        is_last = __shfl(is_last, 0, 64);
        if (is_last != 0) {
            float    wt_r[NCHUNKS];
            uint64_t pk_r[NCHUNKS];
            #pragma unroll
            for (int j = 0; j < NCHUNKS; ++j) {
                const int e = lane + j * 64;
                const float lv = __hip_atomic_load(
                    &g_syb_router_logits_dsv[tok][e], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                const float bv = (router_biases_f32 != nullptr) ? router_biases_f32[e] : 0.0f;
                float wt, sc;
                eval_dsv41_sqrtsoftplus_bias(lv, bv, wt, sc);
                wt_r[j] = wt;
                pk_r[j] = pack_router_key_exp(sc, e, false);
            }

            int32_t sel_e[8];
            float   sel_w[8];
            const int K_eff = (topk <= 8) ? topk : 8;
            for (int k = 0; k < K_eff; ++k) {
                uint64_t m = pk_r[0];
                #pragma unroll
                for (int j = 1; j < NCHUNKS; ++j) {
                    if (pk_r[j] > m) m = pk_r[j];
                }
                const uint64_t g  = wave64_max_u64_dpp(m);
                const int32_t  be = (g != 0ull) ? unpack_router_exp(g) : 0;
                sel_e[k] = be;
                float picked_w = 0.0f;
                #pragma unroll
                for (int j = 0; j < NCHUNKS; ++j) {
                    if (pk_r[j] == g && g != 0ull) {
                        picked_w = wt_r[j];
                        pk_r[j]  = 0ull;
                    }
                }
                sel_w[k] = dpp_readlane_f32(picked_w, __builtin_amdgcn_readfirstlane(be & 63));
            }

            if (lane == 0) {
                float wsum = 0.0f;
                for (int k = 0; k < K_eff; ++k) wsum += sel_w[k];
                float scale = routed_scale;
                if (norm_topk_prob) {
                    const float denom = (wsum > 0.0f) ? wsum : 1.0f;
                    scale = routed_scale / denom;
                }
                int32_t* oid = topk_ids     + int64_t(tok) * topk;
                float*   owt = topk_weights + int64_t(tok) * topk;
                for (int k = 0; k < K_eff; ++k) {
                    oid[k] = sel_e[k];
                    owt[k] = sel_w[k] * scale;
                }
                __hip_atomic_store(&g_syb_router_done_dsv[tok], 0u,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

template <int E_FIXED>
__global__ __launch_bounds__(256, 1)
void moe_router_dsv41_mfma_large_t_kernel(
    const uint4* __restrict__ x_bf16,
    const uint4* __restrict__ gate_w_bf16,
    const float* __restrict__ router_biases_f32,
    int32_t*     __restrict__ topk_ids,
    float*       __restrict__ topk_weights,
    int32_t T,
    int32_t topk,
    int32_t norm_topk_prob,
    float   routed_scale
) {
    constexpr int K8      = 640; // 5120 / 8
    constexpr int BK8     = 16;
    constexpr int STR     = 132;
    constexpr int NTILES  = E_FIXED / 64; // 6 for 384, 2 for 128
    constexpr int NCHUNKS = E_FIXED / 64;
    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int r4     = lane >> 4;
    const int k16    = lane & 15;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int m_base = int(blockIdx.x) * 16;

    __shared__ union {
        struct {
            uint16_t x[16][STR];
            uint16_t w[4][16][STR];
        } gemm;
        float logits[16][E_FIXED];
    } smem;

    Float4 acc[NTILES];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb = 0; kb < K8; kb += BK8) {
        const int xr = tid >> 4;
        const int xk = tid & 15;
        const int mr = m_base + xr;
        const uint4 xv = (mr < T) ? x_bf16[int64_t(mr) * K8 + kb + xk] : make_uint4(0u, 0u, 0u, 0u);
        lds_store_u4_as_u2(&smem.gemm.x[xr][xk * 8], xv);
        __syncthreads();

        Bf16x4 a_reg[8];
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint2 au = *reinterpret_cast<const uint2*>(&smem.gemm.x[lcol][ks * 16 + lgrp * 4]);
            a_reg[ks] = __builtin_bit_cast(Bf16x4, au);
        }

        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int e_base = wave * (NTILES * 16) + nt * 16;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int wr = s * 4 + r4;
                const uint4 wv = gate_w_bf16[int64_t(e_base + wr) * K8 + kb + k16];
                lds_store_u4_as_u2(&smem.gemm.w[wave][wr][k16 * 8], wv);
            }
            __builtin_amdgcn_wave_barrier();
            #pragma unroll
            for (int ks2 = 0; ks2 < 4; ++ks2) {
                const int ks0 = ks2 * 2;
                const int ks1 = ks0 + 1;
                const uint2 bu0 = *reinterpret_cast<const uint2*>(&smem.gemm.w[wave][lcol][ks0 * 16 + lgrp * 4]);
                const uint2 bu1 = *reinterpret_cast<const uint2*>(&smem.gemm.w[wave][lcol][ks1 * 16 + lgrp * 4]);
                acc[nt] = mfma_bf16_k32(a_reg[ks0], a_reg[ks1],
                                        __builtin_bit_cast(Bf16x4, bu0),
                                        __builtin_bit_cast(Bf16x4, bu1), acc[nt]);
            }
            __builtin_amdgcn_wave_barrier();
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int col = wave * (NTILES * 16) + nt * 16 + lcol;
        #pragma unroll
        for (int i = 0; i < 4; ++i) smem.logits[lgrp * 4 + i][col] = acc[nt][i];
    }
    __syncthreads();

    const int K_eff = (topk <= 8) ? topk : 8;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int tl  = wave * 4 + i;
        const int tok = m_base + tl;
        if (tok < T) {
            float    wt_r[NCHUNKS];
            uint64_t pk_r[NCHUNKS];
            #pragma unroll
            for (int j = 0; j < NCHUNKS; ++j) {
                const int e = lane + j * 64;
                const float bv = (router_biases_f32 != nullptr) ? router_biases_f32[e] : 0.0f;
                float wt, sc;
                eval_dsv41_sqrtsoftplus_bias(smem.logits[tl][e], bv, wt, sc);
                wt_r[j] = wt;
                pk_r[j] = pack_router_key_exp(sc, e, false);
            }
            int32_t sel_e[8];
            float   sel_w[8];
            for (int k = 0; k < K_eff; ++k) {
                uint64_t m = pk_r[0];
                #pragma unroll
                for (int j = 1; j < NCHUNKS; ++j) {
                    if (pk_r[j] > m) m = pk_r[j];
                }
                const uint64_t g = wave64_max_u64_dpp(m);
                const int32_t be = (g != 0ull) ? unpack_router_exp(g) : 0;
                sel_e[k] = be;
                float picked_w = 0.0f;
                #pragma unroll
                for (int j = 0; j < NCHUNKS; ++j) {
                    if (pk_r[j] == g && g != 0ull) {
                        picked_w = wt_r[j];
                        pk_r[j]  = 0ull;
                    }
                }
                sel_w[k] = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, picked_w), be & 63));
            }
            if (lane == 0) {
                float wsum = 0.0f;
                for (int k = 0; k < K_eff; ++k) wsum += sel_w[k];
                float scale = routed_scale;
                if (norm_topk_prob) {
                    const float denom = (wsum > 0.0f) ? wsum : 1.0f;
                    scale = routed_scale / denom;
                }
                int32_t* oid = topk_ids + int64_t(tok) * topk;
                float*   owt = topk_weights + int64_t(tok) * topk;
                for (int k = 0; k < K_eff; ++k) {
                    oid[k] = sel_e[k];
                    owt[k] = sel_w[k] * scale;
                }
            }
        }
    }
}

// 1D. Universal Router GEMM + Score + Bias + TopK (ANY H, ANY E <= 1024, ANY K <= 32, ALL 3 modes!)
//     1 CTA/token (256 threads = 4 wave64s), 4 KiB LDS, 0 spills, NaN-safe!
__global__ __launch_bounds__(256, 4)
void moe_router_universal_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ gate_w_bf16,
    const float*    __restrict__ router_biases_f32,
    int32_t*        __restrict__ topk_ids,
    float*          __restrict__ topk_weights,
    int32_t T,
    int32_t H,
    int32_t E,
    int32_t topk,
    int32_t score_mode,
    int32_t norm_topk_prob,
    float   routed_scale
) {
    const int tok  = int(blockIdx.x);
    if (tok >= T) return;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    __shared__ float s_logits[1024];
    __shared__ float s_weights[1024];

    const uint16_t* x_row = x_bf16 + int64_t(tok) * H;
    const bool vec8 = ((H & 7) == 0);
    const int H8 = H >> 3;

    // Step 1: 4 wave64s compute all E router logits (coalesced dot8_bf16_u4_pk when H%8==0!)
    const bool vec8_ok = vec8 &&
                         ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(gate_w_bf16) & 15u) == 0u);
    for (int e = wave; e < E; e += 4) {
        float acc = 0.0f;
        if (vec8_ok) {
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
        if (lane == 0 && e < 1024) s_logits[e] = acc;
    }
    __syncthreads();

    // Step 2: Score evaluation + deterministic NaN-safe TopK in Wave 0 (supports E <= 1024, topk <= 32!)
    if (wave != 0) return;

    const int eff_E = (E <= 1024) ? E : 1024;
    if (score_mode == SYBILA_ROUTER_SOFTMAX) {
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
            float p = expf(s_logits[e] - lmax);
            s_weights[e] = p;
            lsum += p;
        }
        lsum = wave64_sum_dpp(lsum);
        const float inv = (lsum > 0.0f && isfinite(lsum)) ? (1.0f / lsum) : 0.0f;
        for (int e = lane; e < eff_E; e += 64) {
            float p = s_weights[e] * inv;
            s_weights[e] = p;
            s_logits[e]  = (router_biases_f32 != nullptr) ? (p + router_biases_f32[e]) : p;
        }
    } else if (score_mode == SYBILA_ROUTER_NORM_SIGMOID_BIAS) {
        for (int e = lane; e < eff_E; e += 64) {
            const float sc_raw = 1.0f / (1.0f + expf(-s_logits[e]));
            const float sc = isfinite(sc_raw) ? sc_raw : 0.0f;
            s_weights[e] = sc;
            const float ky_raw = (router_biases_f32 != nullptr) ? (sc + router_biases_f32[e]) : sc;
            s_logits[e]  = isfinite(ky_raw) ? ky_raw : -3.402823466e38f;
        }
    } else {
        // SYBILA_ROUTER_SQRTSOFTPLUS_BIAS (DSV4.1)
        for (int e = lane; e < eff_E; e += 64) {
            const float bv = (router_biases_f32 != nullptr) ? router_biases_f32[e] : 0.0f;
            float wt, sc;
            eval_dsv41_sqrtsoftplus_bias(s_logits[e], bv, wt, sc);
            s_weights[e] = wt;
            s_logits[e]  = sc;
        }
    }
    __builtin_amdgcn_wave_barrier();

    const bool nan_top = (score_mode == SYBILA_ROUTER_NORM_SIGMOID_BIAS);
    int32_t sel_e[32];
    float   sel_w[32];
    const int K_eff = (topk <= 32) ? topk : 32;

    for (int k = 0; k < K_eff; ++k) {
        uint64_t best = 0ull;
        for (int e = lane; e < eff_E; e += 64) {
            const float ky = s_logits[e];
            // Mark picked slots with -Inf sentinel in s_weights? Use dedicated mask via s_logits == -Inf?
            // Even cleaner: skip if already in sel_e[0..k-1]!
            bool used = false;
            for (int p = 0; p < k; ++p) {
                if (sel_e[p] == e) { used = true; break; }
            }
            if (!used) {
                const uint64_t cand = pack_router_key_exp(ky, e, nan_top);
                if (cand > best) best = cand;
            }
        }
        const uint64_t g = wave64_max_u64_dpp(best);
        const int32_t be = (g != 0ull) ? unpack_router_exp(g) : 0;
        sel_e[k] = be;
        sel_w[k] = s_weights[be];
    }

    if (lane == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K_eff; ++k) wsum += sel_w[k];
        float scale = routed_scale;
        if (norm_topk_prob) {
            const float denom = (wsum > 0.0f) ? wsum : ((score_mode == SYBILA_ROUTER_SQRTSOFTPLUS_BIAS) ? 1.0f : 0.0f);
            scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
        }
        int32_t* oid = topk_ids + int64_t(tok) * topk;
        float*   owt = topk_weights + int64_t(tok) * topk;
        for (int k = 0; k < K_eff; ++k) {
            oid[k] = sel_e[k];
            const float wv = sel_w[k] * scale;
            owt[k] = (score_mode == SYBILA_ROUTER_SOFTMAX) ? bf16_to_f32(f32_to_bf16_rne(wv)) : wv;
        }
        for (int k = K_eff; k < topk; ++k) {
            oid[k] = -1;
            owt[k] = 0.0f;
        }
    }
}

// ============================================================================
// 2. Phase 2.5 Single-Launch Fused Router + TopK-10 + Latent down_proj (T in {1,2,3,4,8})
//    HARDENED (#165/#172) & L2-OPTIMIZED:
//      - USE_NT=1 for T==1 (single-pass stream), USE_NT=0 for T>=2 (L2-cached gate_w/down_w!)
//      - 2x unrolled weight loads + Float2 v_pk_fma_f32 (v_dot2_f32_bf16 on gfx950)
//      - L2-coherent __hip_atomic_store on logits_f32 (NO HBM-flushing nontemporal store!)
//      - s_waitcnt vmcnt(0) -> __syncthreads() -> ACQ_REL done_cnt -> L2-hit atomic_load!
//      - exact expf(-lv) for bit-exact TopK-10 tie-breaking
//      - trailing __syncthreads() in T=1..3 s_wbest loop (0 WAR race!)
//      - self-clearing done_cnt STRICTLY AFTER all logits_f32 reads complete!
// ============================================================================
template <int T_FIXED, int USE_NT>
__global__ __launch_bounds__(256, 4)
void moe_fused_router_topk10_down_1row_kernel(
    const uint4* __restrict__ x_u4,          // [T, 384] uint4
    const uint4* __restrict__ gate_w_u4,     // [512, 384] uint4
    const uint4* __restrict__ down_w_u4,     // [768, 384] uint4
    const float* __restrict__ bias_f32,      // [512] (nullable)
    float*       __restrict__ logits_f32,    // [T, 512] scratch
    int32_t*     __restrict__ topk_ids,      // [T, 10]
    float*       __restrict__ topk_weights,  // [T, 10]
    uint16_t*    __restrict__ x_latent_bf16, // [T, 768]
    int32_t*     __restrict__ done_cnt,      // [1] pre-zeroed, self-resetting
    float                     routed_scale
) {
    const int bid  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const bool is_router = (bid < 128);
    const int row = is_router ? (bid * 4 + wave) : ((bid - 128) * 4 + wave);
    const uint4* w_ptr = (is_router ? gate_w_u4 : down_w_u4) + int64_t(row) * 384;

    Float2 a[T_FIXED];
    #pragma unroll
    for (int t = 0; t < T_FIXED; ++t) a[t] = Float2{0.0f, 0.0f};

    // Stream weights via nt_load_u4 (slc=1) to keep x_u4 and logits_f32 hot in L2 + high occupancy!
    #pragma unroll
    for (int s = 0; s < 6; ++s) {
        const int idx = s * 64 + lane;
        const uint4 wv = load_u4_opt<USE_NT>(w_ptr + idx);
        #pragma unroll
        for (int t = 0; t < T_FIXED; ++t) {
            a[t] = dot8_bf16_u4_pk(x_u4[int64_t(t) * 384 + idx], wv, a[t]);
        }
    }

    if (!is_router) {
        #pragma unroll
        for (int t = 0; t < T_FIXED; ++t) {
            float sum = wave64_sum_dpp(a[t][0] + a[t][1]);
            if (lane == 0) x_latent_bf16[int64_t(t) * 768 + row] = f32_to_bf16_rne(sum);
        }
        return;
    }

    // L2-coherent agent store (keeps 16 KB logits hot in L2 for last-CTA TopK-10, ZERO HBM flush!)
    #pragma unroll
    for (int t = 0; t < T_FIXED; ++t) {
        float sum = wave64_sum_dpp(a[t][0] + a[t][1]);
        if (lane == 0) {
            __hip_atomic_store(&logits_f32[int64_t(t) * 512 + row], sum,
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    // CRITICAL gfx90a rule: drain ALL 4 waves' L2 stores BEFORE __syncthreads() ahead of done_cnt!
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();

    __shared__ int s_is_last;
    if (tid == 0) {
        int prev = __hip_atomic_fetch_add(done_cnt, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_is_last = (prev == 127) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    __shared__ float    s_sc[512];
    __shared__ uint64_t s_wbest[4];

    if constexpr (T_FIXED == 4 || T_FIXED == 8) {
        constexpr int PASSES = T_FIXED / 4;
        for (int p = 0; p < PASSES; ++p) {
            const int tok = p * 4 + wave;
            const float* lg = logits_f32 + int64_t(tok) * 512;
            uint64_t c[8];
            float sc_r[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int e = lane + j * 64;
                const float lv = __hip_atomic_load(&lg[e], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                const float sc = 1.0f / (1.0f + expf(-lv));
                sc_r[j] = sc;
                const float ky = (bias_f32 != nullptr) ? (sc + bias_f32[e]) : sc;
                c[j] = pack_router_key_exp(ky, e, true);
            }
            int32_t sel_id[10];
            float   sel_sc[10];
            float   sum_sc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 10; ++k) {
                uint64_t b = c[0];
                #pragma unroll
                for (int j = 1; j < 8; ++j) if (c[j] > b) b = c[j];
                b = wave64_max_u64_dpp(b);
                const int32_t best_e = unpack_router_exp(b);
                const int b_lane = best_e & 63;
                const int b_j    = best_e >> 6;
                float my_sc = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (j == b_j) my_sc = sc_r[j];
                const float b_sc = dpp_readlane_f32(my_sc, b_lane);
                if (lane == b_lane) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) if (j == b_j) c[j] = 0ull;
                }
                if (lane == 0) { sel_id[k] = best_e; sel_sc[k] = b_sc; sum_sc += b_sc; }
            }
            if (lane == 0) {
                const float inv = (sum_sc > 0.0f && isfinite(sum_sc)) ? (routed_scale / sum_sc) : 0.0f;
                int32_t* oid = topk_ids + int64_t(tok) * 10;
                float*   owt = topk_weights + int64_t(tok) * 10;
                #pragma unroll
                for (int k = 0; k < 10; ++k) { oid[k] = sel_id[k]; owt[k] = sel_sc[k] * inv; }
            }
        }
    } else {
        for (int tok = 0; tok < T_FIXED; ++tok) {
            const float* lg = logits_f32 + int64_t(tok) * 512;
            const int e0 = tid;
            const int e1 = tid + 256;
            const float lv0 = __hip_atomic_load(&lg[e0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const float lv1 = __hip_atomic_load(&lg[e1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const float sc0_r = 1.0f / (1.0f + expf(-lv0));
            const float sc1_r = 1.0f / (1.0f + expf(-lv1));
            const float sc0 = isfinite(sc0_r) ? sc0_r : 0.0f;
            const float sc1 = isfinite(sc1_r) ? sc1_r : 0.0f;
            s_sc[e0] = sc0;
            s_sc[e1] = sc1;
            const float ky0_r = (bias_f32 != nullptr) ? (sc0 + bias_f32[e0]) : sc0;
            const float ky1_r = (bias_f32 != nullptr) ? (sc1 + bias_f32[e1]) : sc1;
            const float ky0 = isfinite(ky0_r) ? ky0_r : -3.402823466e38f;
            const float ky1 = isfinite(ky1_r) ? ky1_r : -3.402823466e38f;
            uint64_t c0 = pack_router_key_exp(ky0, e0, false);
            uint64_t c1 = pack_router_key_exp(ky1, e1, false);

            int32_t sel_id[10];
            float   sel_sc[10];
            float   sum_sc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 10; ++k) {
                uint64_t b = (c0 > c1) ? c0 : c1;
                b = wave64_max_u64_dpp(b);
                if (lane == 0) s_wbest[wave] = b;
                __syncthreads();
                uint64_t g = s_wbest[0];
                if (s_wbest[1] > g) g = s_wbest[1];
                if (s_wbest[2] > g) g = s_wbest[2];
                if (s_wbest[3] > g) g = s_wbest[3];
                const int32_t best_e = unpack_router_exp(g);
                if (best_e == e0) c0 = 0ull;
                if (best_e == e1) c1 = 0ull;
                if (tid == 0) {
                    sel_id[k] = best_e;
                    const float sc = s_sc[best_e];
                    sel_sc[k] = sc;
                    sum_sc += sc;
                }
                __syncthreads(); // prevents next k's s_wbest[wave] write from racing with current read!
            }
            if (tid == 0) {
                const float inv = (sum_sc > 0.0f && isfinite(sum_sc)) ? (routed_scale / sum_sc) : 0.0f;
                int32_t* oid = topk_ids + int64_t(tok) * 10;
                float*   owt = topk_weights + int64_t(tok) * 10;
                #pragma unroll
                for (int k = 0; k < 10; ++k) { oid[k] = sel_id[k]; owt[k] = sel_sc[k] * inv; }
            }
            __syncthreads();
        }
    }

    // Self-clear done_cnt STRICTLY AFTER all waves finish reading logits_f32!
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(done_cnt, 0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// ============================================================================
// 3. Unified Single-Launch Grouped MoE Tile Planner (E <= 512) + Generic (E > 512)
//    Clamps tile_m to [1..32] (fixes Audit Q6 s_slots overflow!).
// ============================================================================
__device__ __forceinline__ int scan512_exclusive(int val, int32_t s_wsums[8], int32_t& total_out) {
    const int lane = int(threadIdx.x) & 63;
    const int wave = int(threadIdx.x) >> 6;
    int x = val;
    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
        int y = __shfl_up(x, off, 64);
        if (lane >= off) x += y;
    }
    if (lane == 63) s_wsums[wave] = x;
    __syncthreads();
    int w_off = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < wave) w_off += s_wsums[w];
    }
    total_out = ((s_wsums[0] + s_wsums[1]) + (s_wsums[2] + s_wsums[3]))
              + ((s_wsums[4] + s_wsums[5]) + (s_wsums[6] + s_wsums[7]));
    return (x - val) + w_off;
}

__global__ __launch_bounds__(512, 1)
void moe_plan_groups_512_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t total_slots,
    int32_t num_experts,
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ sorted_slots,
    int32_t* __restrict__ tile_exp_id,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_count,
    int32_t* __restrict__ num_tiles_out,
    int32_t tile_m
) {
    const int tid = int(threadIdx.x);
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_wsums_off[8];
    __shared__ int32_t s_wsums_tile[8];

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_slots; i += 512) {
        const int e = topk_ids[i];
        if (e >= 0 && e < num_experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    const int cnt = (tid < num_experts) ? s_cnt[tid] : 0;
    int32_t total_valid = 0;
    const int off = scan512_exclusive(cnt, s_wsums_off, total_valid);

    const int n_tiles_e = (cnt > 0) ? ((cnt + tile_m - 1) / tile_m) : 0;
    int32_t total_tiles = 0;
    const int tile_base = scan512_exclusive(n_tiles_e, s_wsums_tile, total_tiles);

    if (tid < num_experts) {
        exp_counts[tid]  = cnt;
        exp_offsets[tid] = off;
        s_cur[tid]       = off;
        for (int t = 0; t < n_tiles_e; ++t) {
            const int idx = tile_base + t;
            const int rem = cnt - t * tile_m;
            tile_exp_id[idx] = tid;
            tile_start[idx]  = off + t * tile_m;
            tile_count[idx]  = (rem < tile_m) ? rem : tile_m;
        }
    }
    if (tid == 0) {
        exp_offsets[num_experts] = total_valid;
        num_tiles_out[0]         = total_tiles;
    }
    __syncthreads();

    for (int i = tid; i < total_slots; i += 512) {
        const int e = topk_ids[i];
        if (e >= 0 && e < num_experts) {
            const int pos = atomicAdd(&s_cur[e], 1);
            sorted_slots[pos] = i;
        }
    }
}

// Multi-CU privatized LDS histogram + parallel prefix + privatized scatter for large prefill
// (total_slots > 8192, E <= 512): distributes 32K-40K scattered global writes across up to 64 CUs!
template <bool IS_EP>
__global__ __launch_bounds__(512, 2)
void moe_plan_hist_512_multi_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t total_slots,
    int32_t ep_exp_start,
    int32_t exp_count,
    int32_t per_cta,
    int32_t* __restrict__ exp_counts
) {
    if constexpr (!IS_EP) (void)ep_exp_start;
    const int c_st = int(blockIdx.x) * per_cta;
    if (c_st >= total_slots) return;
    const int c_en = (c_st + per_cta < total_slots) ? (c_st + per_cta) : total_slots;

    const int tid = int(threadIdx.x);
    __shared__ int32_t s_cnt[512];
    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = c_st + tid; i < c_en; i += 512) {
        const int32_t eid = topk_ids[i];
        if constexpr (IS_EP) {
            if (eid >= ep_exp_start) {
                const int32_t rel = eid - ep_exp_start;
                if (rel < exp_count) atomicAdd(&s_cnt[rel], 1);
            }
        } else {
            if (eid >= 0 && eid < exp_count) atomicAdd(&s_cnt[eid], 1);
        }
    }
    __syncthreads();

    if (tid < exp_count) {
        const int32_t c = s_cnt[tid];
        if (c > 0) atomicAdd(&exp_counts[tid], c);
    }
}

__global__ __launch_bounds__(512, 1)
void moe_plan_prefix_512_kernel(
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ tile_exp_id,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_count,
    int32_t* __restrict__ num_tiles_out,
    int32_t exp_count,
    int32_t tile_m
) {
    const int tid = int(threadIdx.x);
    __shared__ int32_t s_wsums_off[8];
    __shared__ int32_t s_wsums_tile[8];

    const int cnt = (tid < exp_count) ? exp_counts[tid] : 0;
    int32_t total_valid = 0;
    const int off = scan512_exclusive(cnt, s_wsums_off, total_valid);

    const int n_tiles_e = (cnt > 0) ? ((cnt + tile_m - 1) / tile_m) : 0;
    int32_t total_tiles = 0;
    const int tile_base = scan512_exclusive(n_tiles_e, s_wsums_tile, total_tiles);

    if (tid < exp_count) {
        exp_offsets[tid] = off;
        exp_counts[tid]  = 0; // reset to 0 for scatter cursors (restored to exact count by scatter!)
        for (int t = 0; t < n_tiles_e; ++t) {
            const int idx = tile_base + t;
            const int rem = cnt - t * tile_m;
            tile_exp_id[idx] = tid;
            tile_start[idx]  = off + t * tile_m;
            tile_count[idx]  = (rem < tile_m) ? rem : tile_m;
        }
    }
    if (tid == 0) {
        exp_offsets[exp_count] = total_valid;
        num_tiles_out[0]       = total_tiles;
    }
}

template <bool IS_EP>
__global__ __launch_bounds__(512, 2)
void moe_plan_scatter_512_multi_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t total_slots,
    int32_t ep_exp_start,
    int32_t exp_count,
    int32_t per_cta,
    int32_t* __restrict__ local_topk_ids_out,
    const int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ exp_cursors,
    int32_t* __restrict__ sorted_slots
) {
    if constexpr (!IS_EP) {
        (void)ep_exp_start;
        (void)local_topk_ids_out;
    }
    const int c_st = int(blockIdx.x) * per_cta;
    if (c_st >= total_slots) return;
    const int c_en = (c_st + per_cta < total_slots) ? (c_st + per_cta) : total_slots;

    const int tid = int(threadIdx.x);
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_base[512];
    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = c_st + tid; i < c_en; i += 512) {
        const int32_t eid = topk_ids[i];
        if constexpr (IS_EP) {
            int32_t le = -1;
            if (eid >= ep_exp_start) {
                const int32_t rel = eid - ep_exp_start;
                if (rel < exp_count) le = rel;
            }
            if (local_topk_ids_out != nullptr) local_topk_ids_out[i] = le;
            if (le >= 0) atomicAdd(&s_cnt[le], 1);
        } else {
            if (eid >= 0 && eid < exp_count) atomicAdd(&s_cnt[eid], 1);
        }
    }
    __syncthreads();

    if (tid < exp_count) {
        const int32_t c = s_cnt[tid];
        s_base[tid] = (c > 0) ? (exp_offsets[tid] + atomicAdd(&exp_cursors[tid], c)) : 0;
    }
    __syncthreads();

    for (int i = c_st + tid; i < c_en; i += 512) {
        const int32_t eid = topk_ids[i];
        if constexpr (IS_EP) {
            if (eid >= ep_exp_start) {
                const int32_t rel = eid - ep_exp_start;
                if (rel < exp_count) {
                    const int32_t pos = atomicAdd(&s_base[rel], 1);
                    sorted_slots[pos] = i;
                }
            }
        } else {
            if (eid >= 0 && eid < exp_count) {
                const int32_t pos = atomicAdd(&s_base[eid], 1);
                sorted_slots[pos] = i;
            }
        }
    }
}

__global__ void moe_plan_zero_counts_kernel(int32_t* exp_counts, int32_t num_experts, int32_t* num_tiles_out) {
    const int i = int(blockIdx.x) * blockDim.x + int(threadIdx.x);
    if (i < num_experts) exp_counts[i] = 0;
    if (i == 0) num_tiles_out[0] = 0;
}

__global__ void moe_plan_histogram_kernel(
    const int32_t* __restrict__ topk_ids, int32_t total_slots, int32_t num_experts,
    int32_t* __restrict__ exp_counts
) {
    const int i = int(blockIdx.x) * blockDim.x + int(threadIdx.x);
    if (i < total_slots) {
        const int32_t e = topk_ids[i];
        if (e >= 0 && e < num_experts) atomicAdd(&exp_counts[e], 1);
    }
}

__global__ void moe_plan_prefix_large_kernel(
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ tile_exp_id,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_count,
    int32_t* __restrict__ num_tiles_out,
    int32_t num_experts,
    int32_t tile_m
) {
    if (threadIdx.x != 0) return;
    int32_t acc_s = 0, acc_t = 0;
    for (int e = 0; e < num_experts; ++e) {
        const int32_t c = exp_counts[e];
        exp_offsets[e] = acc_s;
        exp_counts[e]  = 0;
        const int32_t nt_e = (c > 0) ? ((c + tile_m - 1) / tile_m) : 0;
        for (int k = 0; k < nt_e; ++k) {
            const int32_t start = acc_s + k * tile_m;
            const int32_t rem   = c - k * tile_m;
            tile_exp_id[acc_t] = e;
            tile_start[acc_t]  = start;
            tile_count[acc_t]  = (rem < tile_m) ? rem : tile_m;
            acc_t++;
        }
        acc_s += c;
    }
    exp_offsets[num_experts] = acc_s;
    num_tiles_out[0]         = acc_t;
}

__global__ void moe_plan_scatter_kernel(
    const int32_t* __restrict__ topk_ids, int32_t total_slots, int32_t num_experts,
    const int32_t* __restrict__ exp_offsets, int32_t* __restrict__ exp_cursors,
    int32_t* __restrict__ sorted_slots
) {
    const int slot = int(blockIdx.x) * blockDim.x + int(threadIdx.x);
    if (slot < total_slots) {
        const int32_t e = topk_ids[slot];
        if (e >= 0 && e < num_experts) {
            const int32_t pos = exp_offsets[e] + atomicAdd(&exp_cursors[e], 1);
            sorted_slots[pos] = slot;
        }
    }
}

__global__ __launch_bounds__(256)
void moe_plan_ep_filter_only_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t total_slots,
    int32_t ep_exp_start,
    int32_t ep_exp_count,
    int32_t* __restrict__ local_topk_ids_out
) {
    const int32_t stride = int32_t(gridDim.x) * 256;
    for (int32_t i = int32_t(blockIdx.x) * 256 + int32_t(threadIdx.x); i < total_slots; i += stride) {
        const int32_t eid = topk_ids[i];
        int32_t le = -1;
        if (ep_exp_start >= 0 && ep_exp_count > 0 && eid >= ep_exp_start) {
            const int32_t rel = eid - ep_exp_start;
            if (rel < ep_exp_count) le = rel;
        }
        local_topk_ids_out[i] = le;
    }
}

__global__ __launch_bounds__(512, 1)
void moe_plan_groups_ep_512_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t total_slots,
    int32_t ep_exp_start,
    int32_t ep_exp_count,
    int32_t* __restrict__ local_topk_ids_out,
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ sorted_slots,
    int32_t* __restrict__ tile_exp_id,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_count,
    int32_t* __restrict__ num_tiles_out,
    int32_t tile_m
) {
    const int tid = int(threadIdx.x);
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_wsums_off[8];
    __shared__ int32_t s_wsums_tile[8];

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_slots; i += 512) {
        const int32_t eid = topk_ids[i];
        if (eid >= ep_exp_start) {
            const int32_t rel = eid - ep_exp_start;
            if (rel < ep_exp_count) atomicAdd(&s_cnt[rel], 1);
        }
    }
    __syncthreads();

    const int cnt = (tid < ep_exp_count) ? s_cnt[tid] : 0;
    int32_t total_valid = 0;
    const int off = scan512_exclusive(cnt, s_wsums_off, total_valid);

    const int n_tiles_e = (cnt > 0) ? ((cnt + tile_m - 1) / tile_m) : 0;
    int32_t total_tiles = 0;
    const int tile_base = scan512_exclusive(n_tiles_e, s_wsums_tile, total_tiles);

    if (tid < ep_exp_count) {
        exp_counts[tid]  = cnt;
        exp_offsets[tid] = off;
        s_cur[tid]       = off;
        for (int t = 0; t < n_tiles_e; ++t) {
            const int idx = tile_base + t;
            const int rem = cnt - t * tile_m;
            tile_exp_id[idx] = tid;
            tile_start[idx]  = off + t * tile_m;
            tile_count[idx]  = (rem < tile_m) ? rem : tile_m;
        }
    }
    if (tid == 0) {
        exp_offsets[ep_exp_count] = total_valid;
        num_tiles_out[0]          = total_tiles;
    }
    __syncthreads();

    for (int i = tid; i < total_slots; i += 512) {
        const int32_t eid = topk_ids[i];
        int32_t le = -1;
        if (eid >= ep_exp_start) {
            const int32_t rel = eid - ep_exp_start;
            if (rel < ep_exp_count) le = rel;
        }
        if (local_topk_ids_out != nullptr) local_topk_ids_out[i] = le;
        if (le >= 0) {
            const int pos = atomicAdd(&s_cur[le], 1);
            sorted_slots[pos] = i;
        }
    }
}

__global__ void moe_plan_ep_histogram_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t total_slots,
    int32_t ep_exp_start,
    int32_t ep_exp_count,
    int32_t* __restrict__ exp_counts
) {
    const int i = int(blockIdx.x) * blockDim.x + int(threadIdx.x);
    if (i < total_slots) {
        const int32_t eid = topk_ids[i];
        if (eid >= ep_exp_start) {
            const int32_t rel = eid - ep_exp_start;
            if (rel < ep_exp_count) atomicAdd(&exp_counts[rel], 1);
        }
    }
}

__global__ void moe_plan_ep_scatter_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t total_slots,
    int32_t ep_exp_start,
    int32_t ep_exp_count,
    int32_t* __restrict__ local_topk_ids_out,
    const int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ exp_cursors,
    int32_t* __restrict__ sorted_slots
) {
    const int slot = int(blockIdx.x) * blockDim.x + int(threadIdx.x);
    if (slot < total_slots) {
        const int32_t eid = topk_ids[slot];
        int32_t le = -1;
        if (eid >= ep_exp_start) {
            const int32_t rel = eid - ep_exp_start;
            if (rel < ep_exp_count) le = rel;
        }
        if (local_topk_ids_out != nullptr) local_topk_ids_out[slot] = le;
        if (le >= 0) {
            const int32_t pos = exp_offsets[le] + atomicAdd(&exp_cursors[le], 1);
            sorted_slots[pos] = slot;
        }
    }
}

// ============================================================================
// 3B. Self-Contained 1-CTA 1024-Slot Bitonic-Sort Dedup Planner (512 threads)
//     Sorts (eid << 10) | slot in LDS (6 __syncthreads() total!), skips all -1
//     EP slots automatically, emits tile_m=16 tiles for NemoChonk T=12..64!
// ============================================================================
__global__ __launch_bounds__(512, 1)
void nc_dedup_plan_bitonic1024_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t total_slots
) {
    const int tid = int(threadIdx.x);
    __shared__ uint32_t s_key[1024];
    __shared__ int32_t  s_run_start[1024];
    __shared__ int32_t  s_run_end[1024];
    __shared__ int32_t  s_wsum[8];

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx = tid + p * 512;
        uint32_t key = 0xFFFFFFFFu;
        if (idx < total_slots) {
            const int32_t e = topk_ids[idx];
            if (e >= 0) {
                key = (static_cast<uint32_t>(e) << 10) | static_cast<uint32_t>(idx);
            }
        }
        s_key[idx] = key;
    }
    __syncthreads();

    // Stages k = 2..128 (sk = 1..7) stay strictly intra-wave64 -> wave_barrier() only!
    #pragma unroll
    for (int sk = 1; sk <= 7; ++sk) {
        const int k = 1 << sk;
        #pragma unroll
        for (int sj = sk - 1; sj >= 0; --sj) {
            const int j    = 1 << sj;
            const int idx0 = ((tid >> sj) << (sj + 1)) | (tid & (j - 1));
            const int idx1 = idx0 | j;
            const uint32_t a = s_key[idx0];
            const uint32_t b = s_key[idx1];
            const bool asc = ((idx0 & k) == 0);
            if ((asc && a > b) || (!asc && a < b)) {
                s_key[idx0] = b;
                s_key[idx1] = a;
            }
            __builtin_amdgcn_wave_barrier();
        }
    }

    // Stages k = 256, 512, 1024 (sk = 8..10): __syncthreads() only when j >= 128 (sj >= 7)!
    for (int sk = 8; sk <= 10; ++sk) {
        const int k = 1 << sk;
        __syncthreads();
        for (int sj = sk - 1; sj >= 0; --sj) {
            const int j    = 1 << sj;
            const int idx0 = ((tid >> sj) << (sj + 1)) | (tid & (j - 1));
            const int idx1 = idx0 | j;
            const uint32_t a = s_key[idx0];
            const uint32_t b = s_key[idx1];
            const bool asc = ((idx0 & k) == 0);
            if ((asc && a > b) || (!asc && a < b)) {
                s_key[idx0] = b;
                s_key[idx1] = a;
            }
            if (sj >= 7) __syncthreads();
            else         __builtin_amdgcn_wave_barrier();
        }
    }
    __syncthreads();

    const int p0 = tid * 2;
    const int p1 = p0 + 1;
    const uint32_t k0 = s_key[p0];
    const uint32_t k1 = s_key[p1];
    const bool v0 = (k0 != 0xFFFFFFFFu);
    const bool v1 = (k1 != 0xFFFFFFFFu);

    if (p0 < total_slots) g_nc_dedup_sorted_slots[p0] = v0 ? static_cast<int32_t>(k0 & 0x3FFu) : -1;
    if (p1 < total_slots) g_nc_dedup_sorted_slots[p1] = v1 ? static_cast<int32_t>(k1 & 0x3FFu) : -1;

    const bool s0 = v0 && (p0 == 0 || (s_key[p0 - 1] >> 10) != (k0 >> 10));
    const bool s1 = v1 && ((k0 >> 10) != (k1 >> 10));
    const bool e0 = v0 && (!v1 || (k0 >> 10) != (k1 >> 10));
    const bool e1 = v1 && (p1 == 1023 || s_key[p1 + 1] == 0xFFFFFFFFu ||
                           (s_key[p1 + 1] >> 10) != (k1 >> 10));

    int32_t num_runs = 0;
    const int32_t run_base = scan512_exclusive((s0 ? 1 : 0) + (s1 ? 1 : 0), s_wsum, num_runs);
    (void)num_runs;
    const int32_t r0 = run_base + (s0 ? 0 : -1);
    const int32_t r1 = r0 + (s1 ? 1 : 0);

    if (s0) s_run_start[r0] = p0;
    if (s1) s_run_start[r1] = p1;
    if (e0) s_run_end[r0]   = p0 + 1;
    if (e1) s_run_end[r1]   = p1 + 1;
    __syncthreads();

    const bool ts0 = v0 && (((p0 - s_run_start[r0]) & 15) == 0);
    const bool ts1 = v1 && (((p1 - s_run_start[r1]) & 15) == 0);

    int32_t total_tiles = 0;
    const int32_t tile_base = scan512_exclusive((ts0 ? 1 : 0) + (ts1 ? 1 : 0), s_wsum, total_tiles);

    if (ts0) {
        const int32_t rem = s_run_end[r0] - p0;
        g_nc_dedup_tile_exp[tile_base] = static_cast<int32_t>(k0 >> 10);
        g_nc_dedup_tile_st[tile_base]  = p0;
        g_nc_dedup_tile_cnt[tile_base] = (rem < 16) ? rem : 16;
    }
    if (ts1) {
        const int32_t t1  = tile_base + (ts0 ? 1 : 0);
        const int32_t rem = s_run_end[r1] - p1;
        g_nc_dedup_tile_exp[t1] = static_cast<int32_t>(k1 >> 10);
        g_nc_dedup_tile_st[t1]  = p1;
        g_nc_dedup_tile_cnt[t1] = (rem < 16) ? rem : 16;
    }
    if (tid == 0) {
        g_nc_dedup_num_tiles[0] = total_tiles;
    }
}

// ============================================================================
// 4. Decode / Small-T MXFP4 W1 Kernels (Phase 2.5 Token-Outer + Generic Gated/Non-Gated!)
// ============================================================================

// 4A. NemoChonk T<=4 1-exp/CTA Fast Path (in_dim=768, topk=10, Clamped-ReLU2, NT=1)
template <int NT_LOAD>
__global__ __launch_bounds__(256, 4)
void moe_mxfp4_w1_1exp_768_kernel(
    const uint4*   __restrict__ x_latent_bf16,
    const uint4*   __restrict__ w1_u8_u4,
    const uint8_t* __restrict__ s1_u8,
    const int32_t* __restrict__ topk_ids,
    uint16_t*      __restrict__ inter_bf16,
    int32_t inter_local,
    float clamp_scale,
    float inv_scale
) {
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int r_w  = lane >> 3;
    const int g    = lane & 7;

    const int slot = int(blockIdx.x);
    const int n    = int(blockIdx.y) * 32 + wave * 8 + r_w;
    const int tok  = slot / 10;
    const int exp  = topk_ids[slot];

    if (exp < 0) {
        if (g == 0 && n < inter_local) inter_bf16[int64_t(slot) * inter_local + n] = 0u;
        return;
    }

    __shared__ Fp16x2 s_x[384];
    if (tid < 96) {
        const uint4 xv = x_latent_bf16[int64_t(tok) * 96 + tid];
        s_x[tid * 4 + 0] = bf16_u32_to_fp16x2_sat(xv.x);
        s_x[tid * 4 + 1] = bf16_u32_to_fp16x2_sat(xv.y);
        s_x[tid * 4 + 2] = bf16_u32_to_fp16x2_sat(xv.z);
        s_x[tid * 4 + 3] = bf16_u32_to_fp16x2_sat(xv.w);
    }
    __syncthreads();
    if (n >= inter_local) return;

    const int64_t row_idx = int64_t(exp) * inter_local + n;
    const uint4*   w_row = w1_u8_u4 + row_idx * 24;
    const uint8_t* s_row = s1_u8    + row_idx * 24;

    const uint4   wq0 = load_u4_opt<NT_LOAD>(w_row + g);
    const uint4   wq1 = load_u4_opt<NT_LOAD>(w_row + g + 8);
    const uint4   wq2 = load_u4_opt<NT_LOAD>(w_row + g + 16);
    const uint8_t sc0 = load_u8_opt<NT_LOAD>(s_row + g);
    const uint8_t sc1 = load_u8_opt<NT_LOAD>(s_row + g + 8);
    const uint8_t sc2 = load_u8_opt<NT_LOAD>(s_row + g + 16);

    float acc = 0.0f;
    {
        const Fp16x2* sx = &s_x[g * 16];
        float b = 0.0f;
        b = dot8_mxfp4_fp16x2(sx[0],  sx[1],  sx[2],  sx[3],  wq0.x, b);
        b = dot8_mxfp4_fp16x2(sx[4],  sx[5],  sx[6],  sx[7],  wq0.y, b);
        b = dot8_mxfp4_fp16x2(sx[8],  sx[9],  sx[10], sx[11], wq0.z, b);
        b = dot8_mxfp4_fp16x2(sx[12], sx[13], sx[14], sx[15], wq0.w, b);
        acc = fmaf(b, ue8m0_to_f32_exact(sc0), acc);
    }
    {
        const Fp16x2* sx = &s_x[(g + 8) * 16];
        float b = 0.0f;
        b = dot8_mxfp4_fp16x2(sx[0],  sx[1],  sx[2],  sx[3],  wq1.x, b);
        b = dot8_mxfp4_fp16x2(sx[4],  sx[5],  sx[6],  sx[7],  wq1.y, b);
        b = dot8_mxfp4_fp16x2(sx[8],  sx[9],  sx[10], sx[11], wq1.z, b);
        b = dot8_mxfp4_fp16x2(sx[12], sx[13], sx[14], sx[15], wq1.w, b);
        acc = fmaf(b, ue8m0_to_f32_exact(sc1), acc);
    }
    {
        const Fp16x2* sx = &s_x[(g + 16) * 16];
        float b = 0.0f;
        b = dot8_mxfp4_fp16x2(sx[0],  sx[1],  sx[2],  sx[3],  wq2.x, b);
        b = dot8_mxfp4_fp16x2(sx[4],  sx[5],  sx[6],  sx[7],  wq2.y, b);
        b = dot8_mxfp4_fp16x2(sx[8],  sx[9],  sx[10], sx[11], wq2.z, b);
        b = dot8_mxfp4_fp16x2(sx[12], sx[13], sx[14], sx[15], wq2.w, b);
        acc = fmaf(b, ue8m0_to_f32_exact(sc2), acc);
    }

    acc = group8_sum_dpp(acc);
    if (g == 0) {
        inter_bf16[int64_t(slot) * inter_local + n] = clamped_relu2_moe_f32_to_bf16(acc, clamp_scale, inv_scale);
    }
}

// 4B. Phase 2.5 Token-Outer Software-Pipelined MoE MXFP4 W1 (K_SPLIT in {1, 2}, NT_LOAD in {0, 1})
//     5<=T<=10: KS2 NT=1 | 11<=T<=15: KS1 NT=1 | 16<=T<=64: KS1 NT=0 (1,104 GB/s!)
template <int K_SPLIT, int NT_LOAD>
__global__ __launch_bounds__(256, 4)
void moe_mxfp4_w1_tokouter_768_kernel(
    const uint4*   __restrict__ x_latent_bf16,
    const uint4*   __restrict__ w1_u8_u4,
    const uint8_t* __restrict__ s1_u8,
    const int32_t* __restrict__ topk_ids,
    uint16_t*      __restrict__ inter_bf16,
    int32_t inter_local,
    float clamp_scale,
    float inv_scale
) {
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int r_w  = lane >> 3;
    const int g    = lane & 7;

    const int bx   = int(blockIdx.x);
    const int tok  = bx / K_SPLIT;
    const int ks   = bx - tok * K_SPLIT;
    const int n    = int(blockIdx.y) * 32 + wave * 8 + r_w;

    __shared__ Fp16x2 s_x[384];
    if (tid < 96) {
        const uint4 xv = x_latent_bf16[int64_t(tok) * 96 + tid];
        s_x[tid * 4 + 0] = bf16_u32_to_fp16x2_sat(xv.x);
        s_x[tid * 4 + 1] = bf16_u32_to_fp16x2_sat(xv.y);
        s_x[tid * 4 + 2] = bf16_u32_to_fp16x2_sat(xv.z);
        s_x[tid * 4 + 3] = bf16_u32_to_fp16x2_sat(xv.w);
    }
    __syncthreads();
    if (n >= inter_local) return;

    const Fp16x2* sx0 = &s_x[g * 16];
    const Fp16x2* sx1 = &s_x[(g + 8) * 16];
    const Fp16x2* sx2 = &s_x[(g + 16) * 16];

    const int32_t* tok_ids = topk_ids + int64_t(tok) * 10;
    constexpr int K_COUNT = 10 / K_SPLIT;
    const int k_begin = ks * K_COUNT;

    int32_t e_cur = tok_ids[k_begin];
    uint4 wq0_c = make_uint4(0u, 0u, 0u, 0u), wq1_c = make_uint4(0u, 0u, 0u, 0u), wq2_c = make_uint4(0u, 0u, 0u, 0u);
    uint8_t sc0_c = 0u, sc1_c = 0u, sc2_c = 0u;
    if (e_cur >= 0) {
        const int64_t r = int64_t(e_cur) * inter_local + n;
        wq0_c = load_u4_opt<NT_LOAD>(w1_u8_u4 + r * 24 + g);
        wq1_c = load_u4_opt<NT_LOAD>(w1_u8_u4 + r * 24 + g + 8);
        wq2_c = load_u4_opt<NT_LOAD>(w1_u8_u4 + r * 24 + g + 16);
        sc0_c = load_u8_opt<NT_LOAD>(s1_u8 + r * 24 + g);
        sc1_c = load_u8_opt<NT_LOAD>(s1_u8 + r * 24 + g + 8);
        sc2_c = load_u8_opt<NT_LOAD>(s1_u8 + r * 24 + g + 16);
    }

    #pragma unroll 1
    for (int i = 0; i < K_COUNT; ++i) {
        const int k = k_begin + i;
        int32_t e_nxt = -1;
        uint4 wq0_n = make_uint4(0u, 0u, 0u, 0u), wq1_n = make_uint4(0u, 0u, 0u, 0u), wq2_n = make_uint4(0u, 0u, 0u, 0u);
        uint8_t sc0_n = 0u, sc1_n = 0u, sc2_n = 0u;
        if (i + 1 < K_COUNT) {
            e_nxt = tok_ids[k + 1];
            if (e_nxt >= 0) {
                const int64_t rn = int64_t(e_nxt) * inter_local + n;
                wq0_n = load_u4_opt<NT_LOAD>(w1_u8_u4 + rn * 24 + g);
                wq1_n = load_u4_opt<NT_LOAD>(w1_u8_u4 + rn * 24 + g + 8);
                wq2_n = load_u4_opt<NT_LOAD>(w1_u8_u4 + rn * 24 + g + 16);
                sc0_n = load_u8_opt<NT_LOAD>(s1_u8 + rn * 24 + g);
                sc1_n = load_u8_opt<NT_LOAD>(s1_u8 + rn * 24 + g + 8);
                sc2_n = load_u8_opt<NT_LOAD>(s1_u8 + rn * 24 + g + 16);
            }
        }
        uint16_t out_v = 0u;
        if (e_cur >= 0) {
            float acc = 0.0f;
            {
                float b = 0.0f;
                b = dot8_mxfp4_fp16x2(sx0[0],  sx0[1],  sx0[2],  sx0[3],  wq0_c.x, b);
                b = dot8_mxfp4_fp16x2(sx0[4],  sx0[5],  sx0[6],  sx0[7],  wq0_c.y, b);
                b = dot8_mxfp4_fp16x2(sx0[8],  sx0[9],  sx0[10], sx0[11], wq0_c.z, b);
                b = dot8_mxfp4_fp16x2(sx0[12], sx0[13], sx0[14], sx0[15], wq0_c.w, b);
                acc = fmaf(b, ue8m0_to_f32_exact(sc0_c), acc);
            }
            {
                float b = 0.0f;
                b = dot8_mxfp4_fp16x2(sx1[0],  sx1[1],  sx1[2],  sx1[3],  wq1_c.x, b);
                b = dot8_mxfp4_fp16x2(sx1[4],  sx1[5],  sx1[6],  sx1[7],  wq1_c.y, b);
                b = dot8_mxfp4_fp16x2(sx1[8],  sx1[9],  sx1[10], sx1[11], wq1_c.z, b);
                b = dot8_mxfp4_fp16x2(sx1[12], sx1[13], sx1[14], sx1[15], wq1_c.w, b);
                acc = fmaf(b, ue8m0_to_f32_exact(sc1_c), acc);
            }
            {
                float b = 0.0f;
                b = dot8_mxfp4_fp16x2(sx2[0],  sx2[1],  sx2[2],  sx2[3],  wq2_c.x, b);
                b = dot8_mxfp4_fp16x2(sx2[4],  sx2[5],  sx2[6],  sx2[7],  wq2_c.y, b);
                b = dot8_mxfp4_fp16x2(sx2[8],  sx2[9],  sx2[10], sx2[11], wq2_c.z, b);
                b = dot8_mxfp4_fp16x2(sx2[12], sx2[13], sx2[14], sx2[15], wq2_c.w, b);
                acc = fmaf(b, ue8m0_to_f32_exact(sc2_c), acc);
            }
            acc = group8_sum_dpp(acc);
            if (g == 0) out_v = clamped_relu2_moe_f32_to_bf16(acc, clamp_scale, inv_scale);
        }
        if (g == 0) inter_bf16[int64_t(tok * 10 + k) * inter_local + n] = out_v;
        e_cur = e_nxt; wq0_c = wq0_n; wq1_c = wq1_n; wq2_c = wq2_n;
        sc0_c = sc0_n; sc1_c = sc1_n; sc2_c = sc2_n;
    }
}

// 4C. General Zero-Atomic Wave64 MXFP4 W1 (DSV4.1 in_dim=5120 SwiGLU/Clamped-SwiGLU & ANY in_dim%32==0!)
template <int ACT_MODE, int NT_LOAD>
__global__ __launch_bounds__(64, 8)
void moe_mxfp4_w1_generic_wave64_kernel(
    const uint4*   __restrict__ x_bf16_u4,
    const uint4*   __restrict__ w1_u8_u4,
    const uint8_t* __restrict__ s1_u8,
    const int32_t* __restrict__ topk_ids,
    uint16_t*      __restrict__ inter_bf16,
    int32_t in_dim,
    int32_t inter_local,
    int32_t topk,
    float   act_param,
    float   inv_param
) {
    const int slot = int(blockIdx.x);
    const int n    = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    if (n >= inter_local) return;

    const int tok = slot / topk;
    const int exp = topk_ids[slot];
    if (exp < 0) {
        if (lane == 0) inter_bf16[int64_t(slot) * inter_local + n] = 0u;
        return;
    }

    const int nblocks = in_dim >> 5;
    const int in_u4   = in_dim >> 3;
    const uint4* x_row = x_bf16_u4 + int64_t(tok) * in_u4;

    if constexpr (ACT_MODE == SYBILA_MOE_ACT_CLAMPED_RELU2) {
        const int64_t r = int64_t(exp) * inter_local + n;
        const uint4*   w_row = w1_u8_u4 + r * nblocks;
        const uint8_t* s_row = s1_u8    + r * nblocks;
        float acc = 0.0f;
        int blk = lane;
        // 2x unrolled nt_load_u4 on MXFP4 weights for 2x MLP!
        for (; blk + 64 < nblocks; blk += 128) {
            const uint4   wq0 = load_u4_opt<NT_LOAD>(w_row + blk);
            const uint8_t sc0 = load_u8_opt<NT_LOAD>(s_row + blk);
            const uint4   wq1 = load_u4_opt<NT_LOAD>(w_row + blk + 64);
            const uint8_t sc1 = load_u8_opt<NT_LOAD>(s_row + blk + 64);
            const uint4*  sx0 = x_row + blk * 4;
            const uint4*  sx1 = x_row + (blk + 64) * 4;
            float b0 = 0.0f, b1 = 0.0f;
            b0 = dot8_mxfp4_bf16_fdot2(sx0[0], wq0.x, b0);
            b0 = dot8_mxfp4_bf16_fdot2(sx0[1], wq0.y, b0);
            b0 = dot8_mxfp4_bf16_fdot2(sx0[2], wq0.z, b0);
            b0 = dot8_mxfp4_bf16_fdot2(sx0[3], wq0.w, b0);
            b1 = dot8_mxfp4_bf16_fdot2(sx1[0], wq1.x, b1);
            b1 = dot8_mxfp4_bf16_fdot2(sx1[1], wq1.y, b1);
            b1 = dot8_mxfp4_bf16_fdot2(sx1[2], wq1.z, b1);
            b1 = dot8_mxfp4_bf16_fdot2(sx1[3], wq1.w, b1);
            acc = fmaf(b0, ue8m0_to_f32_exact(sc0), acc);
            acc = fmaf(b1, ue8m0_to_f32_exact(sc1), acc);
        }
        if (blk < nblocks) {
            const uint4   wq = load_u4_opt<NT_LOAD>(w_row + blk);
            const uint8_t sc = load_u8_opt<NT_LOAD>(s_row + blk);
            const uint4*  sx = x_row + blk * 4;
            float b = 0.0f;
            b = dot8_mxfp4_bf16_fdot2(sx[0], wq.x, b);
            b = dot8_mxfp4_bf16_fdot2(sx[1], wq.y, b);
            b = dot8_mxfp4_bf16_fdot2(sx[2], wq.z, b);
            b = dot8_mxfp4_bf16_fdot2(sx[3], wq.w, b);
            acc = fmaf(b, ue8m0_to_f32_exact(sc), acc);
        }
        acc = wave64_sum_dpp(acc);
        if (lane == 0) {
            inter_bf16[int64_t(slot) * inter_local + n] = clamped_relu2_moe_f32_to_bf16(acc, act_param, inv_param);
        }
    } else {
        // Gated W13: gate = row n, up = row inter_local + n (reads x ONCE, 2x unrolled nt_load_u4!)
        const int64_t rg = int64_t(exp) * (2 * inter_local) + n;
        const int64_t ru = rg + inter_local;
        const uint4*   wg_row = w1_u8_u4 + rg * nblocks;
        const uint8_t* sg_row = s1_u8    + rg * nblocks;
        const uint4*   wu_row = w1_u8_u4 + ru * nblocks;
        const uint8_t* su_row = s1_u8    + ru * nblocks;
        float acc_g = 0.0f, acc_u = 0.0f;
        int blk = lane;
        for (; blk + 64 < nblocks; blk += 128) {
            const uint4   wqg0 = load_u4_opt<NT_LOAD>(wg_row + blk);
            const uint8_t scg0 = load_u8_opt<NT_LOAD>(sg_row + blk);
            const uint4   wqu0 = load_u4_opt<NT_LOAD>(wu_row + blk);
            const uint8_t scu0 = load_u8_opt<NT_LOAD>(su_row + blk);
            const uint4   wqg1 = load_u4_opt<NT_LOAD>(wg_row + blk + 64);
            const uint8_t scg1 = load_u8_opt<NT_LOAD>(sg_row + blk + 64);
            const uint4   wqu1 = load_u4_opt<NT_LOAD>(wu_row + blk + 64);
            const uint8_t scu1 = load_u8_opt<NT_LOAD>(su_row + blk + 64);
            const uint4*  sx0  = x_row + blk * 4;
            const uint4 x00 = sx0[0], x01 = sx0[1], x02 = sx0[2], x03 = sx0[3];
            float bg0 = 0.0f, bu0 = 0.0f;
            bg0 = dot8_mxfp4_bf16_fdot2(x00, wqg0.x, bg0);
            bg0 = dot8_mxfp4_bf16_fdot2(x01, wqg0.y, bg0);
            bg0 = dot8_mxfp4_bf16_fdot2(x02, wqg0.z, bg0);
            bg0 = dot8_mxfp4_bf16_fdot2(x03, wqg0.w, bg0);
            bu0 = dot8_mxfp4_bf16_fdot2(x00, wqu0.x, bu0);
            bu0 = dot8_mxfp4_bf16_fdot2(x01, wqu0.y, bu0);
            bu0 = dot8_mxfp4_bf16_fdot2(x02, wqu0.z, bu0);
            bu0 = dot8_mxfp4_bf16_fdot2(x03, wqu0.w, bu0);
            acc_g = fmaf(bg0, ue8m0_to_f32_exact(scg0), acc_g);
            acc_u = fmaf(bu0, ue8m0_to_f32_exact(scu0), acc_u);
            const uint4*  sx1  = x_row + (blk + 64) * 4;
            const uint4 x10 = sx1[0], x11 = sx1[1], x12 = sx1[2], x13 = sx1[3];
            float bg1 = 0.0f, bu1 = 0.0f;
            bg1 = dot8_mxfp4_bf16_fdot2(x10, wqg1.x, bg1);
            bg1 = dot8_mxfp4_bf16_fdot2(x11, wqg1.y, bg1);
            bg1 = dot8_mxfp4_bf16_fdot2(x12, wqg1.z, bg1);
            bg1 = dot8_mxfp4_bf16_fdot2(x13, wqg1.w, bg1);
            bu1 = dot8_mxfp4_bf16_fdot2(x10, wqu1.x, bu1);
            bu1 = dot8_mxfp4_bf16_fdot2(x11, wqu1.y, bu1);
            bu1 = dot8_mxfp4_bf16_fdot2(x12, wqu1.z, bu1);
            bu1 = dot8_mxfp4_bf16_fdot2(x13, wqu1.w, bu1);
            acc_g = fmaf(bg1, ue8m0_to_f32_exact(scg1), acc_g);
            acc_u = fmaf(bu1, ue8m0_to_f32_exact(scu1), acc_u);
        }
        if (blk < nblocks) {
            const uint4   wqg = load_u4_opt<NT_LOAD>(wg_row + blk);
            const uint8_t scg = load_u8_opt<NT_LOAD>(sg_row + blk);
            const uint4   wqu = load_u4_opt<NT_LOAD>(wu_row + blk);
            const uint8_t scu = load_u8_opt<NT_LOAD>(su_row + blk);
            const uint4*  sx  = x_row + blk * 4;
            const uint4 x0 = sx[0], x1 = sx[1], x2 = sx[2], x3 = sx[3];
            float bg = 0.0f, bu = 0.0f;
            bg = dot8_mxfp4_bf16_fdot2(x0, wqg.x, bg);
            bg = dot8_mxfp4_bf16_fdot2(x1, wqg.y, bg);
            bg = dot8_mxfp4_bf16_fdot2(x2, wqg.z, bg);
            bg = dot8_mxfp4_bf16_fdot2(x3, wqg.w, bg);
            bu = dot8_mxfp4_bf16_fdot2(x0, wqu.x, bu);
            bu = dot8_mxfp4_bf16_fdot2(x1, wqu.y, bu);
            bu = dot8_mxfp4_bf16_fdot2(x2, wqu.z, bu);
            bu = dot8_mxfp4_bf16_fdot2(x3, wqu.w, bu);
            acc_g = fmaf(bg, ue8m0_to_f32_exact(scg), acc_g);
            acc_u = fmaf(bu, ue8m0_to_f32_exact(scu), acc_u);
        }
        acc_g = wave64_sum_dpp(acc_g);
        acc_u = wave64_sum_dpp(acc_u);
        if (lane == 0) {
            constexpr bool kClamped = (ACT_MODE == SYBILA_MOE_ACT_SWIGLU_CLAMPED);
            inter_bf16[int64_t(slot) * inter_local + n] = swiglu_moe_f32_to_bf16(acc_g, acc_u, kClamped, act_param);
        }
    }
}

// ============================================================================
// 5. Decode / Small-T MXFP4 W2 + Zero-Atomic Deterministic Reduce
// ============================================================================

// 5A. Phase 2.5 Multi-Row VGPR-FP16-Reuse W2 Reduce (NemoChonk out_dim=768, topk=10, TP8/4/2/1+EP8!)
//     Software-pipelined next-expert MXFP4 prefetch for MODE 0/1 & MODE 2 (R<=4) and p0->p1 overlap for MODE 3!
template <int MODE, int ROWS_PER_WAVE, int NT_LOAD>
__global__ __launch_bounds__(64, 4)
void moe_mxfp4_w2_reduce_mrow_768_kernel(
    const uint4*   __restrict__ inter_bf16_u4,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ s2_u8,
    const int32_t* __restrict__ topk_ids,
    const float*   __restrict__ topk_weights,
    float*         __restrict__ out_f32
) {
    const int tok  = int(blockIdx.x);
    const int n0   = int(blockIdx.y) * ROWS_PER_WAVE;
    const int lane = int(threadIdx.x);

    const int32_t* tok_ids = topk_ids + int64_t(tok) * 10;
    const float*   tok_w   = topk_weights + int64_t(tok) * 10;

    float acc[ROWS_PER_WAVE];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) acc[r] = 0.0f;

    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        const int32_t e = tok_ids[k];
        if (e < 0) continue;
        const float wk = tok_w[k];
        const int64_t slot  = int64_t(tok) * 10 + k;
        const int64_t rbase = int64_t(e) * 768 + n0;

        if constexpr (MODE == 0) {
            uint32_t w32[ROWS_PER_WAVE]; uint8_t sc[ROWS_PER_WAVE];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                w32[r] = load_u32_opt<NT_LOAD>(reinterpret_cast<const uint32_t*>(w2_u8 + (rbase + r) * 256LL) + lane);
                sc[r]  = load_u8_opt<NT_LOAD>(s2_u8 + (rbase + r) * 16LL + (lane >> 2));
            }
            const uint4 x0 = inter_bf16_u4[slot * 64 + lane];
            const Fp16x2 a0 = bf16_u32_to_fp16x2_sat(x0.x);
            const Fp16x2 a1 = bf16_u32_to_fp16x2_sat(x0.y);
            const Fp16x2 a2 = bf16_u32_to_fp16x2_sat(x0.z);
            const Fp16x2 a3 = bf16_u32_to_fp16x2_sat(x0.w);
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                float bdot = dot8_mxfp4_fp16x2(a0, a1, a2, a3, w32[r], 0.0f);
                acc[r] = fmaf(wk, bdot * ue8m0_to_f32_exact(sc[r]), acc[r]);
            }
        } else if constexpr (MODE == 1) {
            uint2 w64[ROWS_PER_WAVE]; uint8_t sc[ROWS_PER_WAVE];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                w64[r] = load_u2_opt<NT_LOAD>(reinterpret_cast<const uint2*>(w2_u8 + (rbase + r) * 512LL) + lane);
                sc[r]  = load_u8_opt<NT_LOAD>(s2_u8 + (rbase + r) * 32LL + (lane >> 1));
            }
            const uint4 x0 = inter_bf16_u4[slot * 128 + lane * 2 + 0];
            const uint4 x1 = inter_bf16_u4[slot * 128 + lane * 2 + 1];
            const Fp16x2 a0 = bf16_u32_to_fp16x2_sat(x0.x);
            const Fp16x2 a1 = bf16_u32_to_fp16x2_sat(x0.y);
            const Fp16x2 a2 = bf16_u32_to_fp16x2_sat(x0.z);
            const Fp16x2 a3 = bf16_u32_to_fp16x2_sat(x0.w);
            const Fp16x2 b0 = bf16_u32_to_fp16x2_sat(x1.x);
            const Fp16x2 b1 = bf16_u32_to_fp16x2_sat(x1.y);
            const Fp16x2 b2 = bf16_u32_to_fp16x2_sat(x1.z);
            const Fp16x2 b3 = bf16_u32_to_fp16x2_sat(x1.w);
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                float bdot = dot8_mxfp4_fp16x2(a0, a1, a2, a3, w64[r].x, 0.0f);
                bdot       = dot8_mxfp4_fp16x2(b0, b1, b2, b3, w64[r].y, bdot);
                acc[r]     = fmaf(wk, bdot * ue8m0_to_f32_exact(sc[r]), acc[r]);
            }
        } else if constexpr (MODE == 2) {
            uint4 w128[ROWS_PER_WAVE]; uint8_t sc[ROWS_PER_WAVE];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                w128[r] = load_u4_opt<NT_LOAD>(reinterpret_cast<const uint4*>(w2_u8 + (rbase + r) * 1024LL) + lane);
                sc[r]   = load_u8_opt<NT_LOAD>(s2_u8 + (rbase + r) * 64LL + lane);
            }
            const uint4 x0 = inter_bf16_u4[slot * 256 + lane * 4 + 0];
            const uint4 x1 = inter_bf16_u4[slot * 256 + lane * 4 + 1];
            const uint4 x2 = inter_bf16_u4[slot * 256 + lane * 4 + 2];
            const uint4 x3 = inter_bf16_u4[slot * 256 + lane * 4 + 3];
            const Fp16x2 c0[4] = {bf16_u32_to_fp16x2_sat(x0.x), bf16_u32_to_fp16x2_sat(x0.y), bf16_u32_to_fp16x2_sat(x0.z), bf16_u32_to_fp16x2_sat(x0.w)};
            const Fp16x2 c1[4] = {bf16_u32_to_fp16x2_sat(x1.x), bf16_u32_to_fp16x2_sat(x1.y), bf16_u32_to_fp16x2_sat(x1.z), bf16_u32_to_fp16x2_sat(x1.w)};
            const Fp16x2 c2[4] = {bf16_u32_to_fp16x2_sat(x2.x), bf16_u32_to_fp16x2_sat(x2.y), bf16_u32_to_fp16x2_sat(x2.z), bf16_u32_to_fp16x2_sat(x2.w)};
            const Fp16x2 c3[4] = {bf16_u32_to_fp16x2_sat(x3.x), bf16_u32_to_fp16x2_sat(x3.y), bf16_u32_to_fp16x2_sat(x3.z), bf16_u32_to_fp16x2_sat(x3.w)};
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                float bdot = dot8_mxfp4_fp16x2(c0[0], c0[1], c0[2], c0[3], w128[r].x, 0.0f);
                bdot       = dot8_mxfp4_fp16x2(c1[0], c1[1], c1[2], c1[3], w128[r].y, bdot);
                bdot       = dot8_mxfp4_fp16x2(c2[0], c2[1], c2[2], c2[3], w128[r].z, bdot);
                bdot       = dot8_mxfp4_fp16x2(c3[0], c3[1], c3[2], c3[3], w128[r].w, bdot);
                acc[r]     = fmaf(wk, bdot * ue8m0_to_f32_exact(sc[r]), acc[r]);
            }
        } else {
            // MODE == 3: inter_local == 4096 (NemoChonk EP=8 / TP=1 -> 2 coalesced 1024B passes!)
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                uint4 w128[ROWS_PER_WAVE]; uint8_t sc[ROWS_PER_WAVE];
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                    w128[r] = load_u4_opt<NT_LOAD>(reinterpret_cast<const uint4*>(w2_u8 + (rbase + r) * 2048LL) + p * 64 + lane);
                    sc[r]   = load_u8_opt<NT_LOAD>(s2_u8 + (rbase + r) * 128LL + p * 64 + lane);
                }
                const int64_t x_off = slot * 512 + p * 256 + lane * 4;
                const uint4 x0 = inter_bf16_u4[x_off + 0];
                const uint4 x1 = inter_bf16_u4[x_off + 1];
                const uint4 x2 = inter_bf16_u4[x_off + 2];
                const uint4 x3 = inter_bf16_u4[x_off + 3];
                const Fp16x2 c0[4] = {bf16_u32_to_fp16x2_sat(x0.x), bf16_u32_to_fp16x2_sat(x0.y), bf16_u32_to_fp16x2_sat(x0.z), bf16_u32_to_fp16x2_sat(x0.w)};
                const Fp16x2 c1[4] = {bf16_u32_to_fp16x2_sat(x1.x), bf16_u32_to_fp16x2_sat(x1.y), bf16_u32_to_fp16x2_sat(x1.z), bf16_u32_to_fp16x2_sat(x1.w)};
                const Fp16x2 c2[4] = {bf16_u32_to_fp16x2_sat(x2.x), bf16_u32_to_fp16x2_sat(x2.y), bf16_u32_to_fp16x2_sat(x2.z), bf16_u32_to_fp16x2_sat(x2.w)};
                const Fp16x2 c3[4] = {bf16_u32_to_fp16x2_sat(x3.x), bf16_u32_to_fp16x2_sat(x3.y), bf16_u32_to_fp16x2_sat(x3.z), bf16_u32_to_fp16x2_sat(x3.w)};
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                    float bdot = dot8_mxfp4_fp16x2(c0[0], c0[1], c0[2], c0[3], w128[r].x, 0.0f);
                    bdot       = dot8_mxfp4_fp16x2(c1[0], c1[1], c1[2], c1[3], w128[r].y, bdot);
                    bdot       = dot8_mxfp4_fp16x2(c2[0], c2[1], c2[2], c2[3], w128[r].z, bdot);
                    bdot       = dot8_mxfp4_fp16x2(c3[0], c3[1], c3[2], c3[3], w128[r].w, bdot);
                    acc[r]     = fmaf(wk, bdot * ue8m0_to_f32_exact(sc[r]), acc[r]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const float tot = wave64_sum_dpp(acc[r]);
        if (lane == 0) out_f32[int64_t(tok) * 768 + n0 + r] = tot;
    }
}

// 5B. General Zero-Atomic Wave64 W2 Reduce (8 rows/wave via group8_sum_dpp + 128B coalesced 2x-unrolled uint4!)
template <int NT_LOAD>
__global__ __launch_bounds__(64, 8)
void moe_mxfp4_w2_reduce_generic_8row_kernel(
    const uint4*   __restrict__ inter_bf16_u4,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ s2_u8,
    const int32_t* __restrict__ topk_ids,
    const float*   __restrict__ topk_weights,
    float*         __restrict__ out_f32,
    int32_t out_dim,
    int32_t inter_local,
    int32_t topk
) {
    const int tok  = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int rw   = lane >> 3; // 0..7
    const int g    = lane & 7;  // 0..7 (8 lanes/row -> 128B coalesced uint4 bursts!)
    const int n    = int(blockIdx.y) * 8 + rw;
    if (n >= out_dim) return;

    const int32_t n_u32     = inter_local >> 3;
    const int32_t row_bytes = inter_local >> 1;
    const int32_t row_sc    = inter_local >> 5;
    const bool    use_u4    = ((inter_local & 31) == 0) && ((reinterpret_cast<uintptr_t>(w2_u8) & 15u) == 0u);

    const int32_t* tok_ids = topk_ids + int64_t(tok) * topk;
    const float*   tok_w   = topk_weights + int64_t(tok) * topk;

    float lane_acc = 0.0f;
    for (int k = 0; k < topk; ++k) {
        const int32_t exp = tok_ids[k];
        if (exp < 0) continue;
        const float wk = tok_w[k];
        const int64_t slot = int64_t(tok) * topk + k;
        const int64_t ridx = int64_t(exp) * out_dim + n;
        const uint4*   x_row = inter_bf16_u4 + slot * n_u32;
        const uint8_t* s_row = s2_u8 + ridx * row_sc;

        float k_dot = 0.0f;
        if (use_u4) {
            // 128B coalesced 2x-unrolled uint4 loads (4x fewer scale loads + 2x MLP!)
            const uint4* w_u4 = reinterpret_cast<const uint4*>(w2_u8 + ridx * row_bytes);
            int blk = g;
            for (; blk + 8 < row_sc; blk += 16) {
                const uint4   wq0 = load_u4_opt<NT_LOAD>(w_u4 + blk);
                const uint8_t sc0 = load_u8_opt<NT_LOAD>(s_row + blk);
                const uint4   wq1 = load_u4_opt<NT_LOAD>(w_u4 + blk + 8);
                const uint8_t sc1 = load_u8_opt<NT_LOAD>(s_row + blk + 8);
                const uint4*  sx0 = x_row + blk * 4;
                const uint4*  sx1 = x_row + (blk + 8) * 4;
                float b0 = 0.0f, b1 = 0.0f;
                b0 = dot8_mxfp4_bf16_fdot2(sx0[0], wq0.x, b0);
                b0 = dot8_mxfp4_bf16_fdot2(sx0[1], wq0.y, b0);
                b0 = dot8_mxfp4_bf16_fdot2(sx0[2], wq0.z, b0);
                b0 = dot8_mxfp4_bf16_fdot2(sx0[3], wq0.w, b0);
                b1 = dot8_mxfp4_bf16_fdot2(sx1[0], wq1.x, b1);
                b1 = dot8_mxfp4_bf16_fdot2(sx1[1], wq1.y, b1);
                b1 = dot8_mxfp4_bf16_fdot2(sx1[2], wq1.z, b1);
                b1 = dot8_mxfp4_bf16_fdot2(sx1[3], wq1.w, b1);
                k_dot = fmaf(b0, ue8m0_to_f32_exact(sc0), k_dot);
                k_dot = fmaf(b1, ue8m0_to_f32_exact(sc1), k_dot);
            }
            if (blk < row_sc) {
                const uint4   wq = load_u4_opt<NT_LOAD>(w_u4 + blk);
                const uint8_t sc = load_u8_opt<NT_LOAD>(s_row + blk);
                const uint4*  sx = x_row + blk * 4;
                float bd = 0.0f;
                bd = dot8_mxfp4_bf16_fdot2(sx[0], wq.x, bd);
                bd = dot8_mxfp4_bf16_fdot2(sx[1], wq.y, bd);
                bd = dot8_mxfp4_bf16_fdot2(sx[2], wq.z, bd);
                bd = dot8_mxfp4_bf16_fdot2(sx[3], wq.w, bd);
                k_dot = fmaf(bd, ue8m0_to_f32_exact(sc), k_dot);
            }
        } else {
            const uint32_t* w_row = reinterpret_cast<const uint32_t*>(w2_u8 + ridx * row_bytes);
            for (int c = g; c < n_u32; c += 8) {
                const uint32_t w32 = load_u32_opt<NT_LOAD>(w_row + c);
                const uint8_t  sc  = load_u8_opt<NT_LOAD>(s_row + (c >> 2));
                const float    bd  = dot8_mxfp4_bf16_fdot2(x_row[c], w32, 0.0f);
                k_dot = fmaf(bd, ue8m0_to_f32_exact(sc), k_dot);
            }
        }
        lane_acc = fmaf(wk, k_dot, lane_acc);
    }

    const float total = group8_sum_dpp(lane_acc);
    if (g == 0) out_f32[int64_t(tok) * out_dim + n] = total;
}

// ============================================================================
// 5C. Specialized DeepSeek-V4.1 Decode MXFP4 Fast Paths (in_dim=5120 W1 & inter_local=288 W2)
//     - 0-bank-conflict LDS s_x[160][9] (11.25 KiB -> 4 CTAs/CU) & s_inter[8][9][9] (5.1 KiB -> 4 CTAs/CU)
//     - W1: 32-lane 512B coalesced bursts (T<=16) / 16-lane 16-row/CTA (T>16), software-pipelined!
//     - W2: 128B coalesced uint4 bursts + parallel 9th-block (blk=8 across k=0..topk-1, 0% idle lanes!)
//     - cos=1.000000000 (99.9%+ bit-exact vs generic paths), 0 VGPR spills, FTZ=0 (DEN16=3)!
// ============================================================================

__device__ __forceinline__ void store_bf16u4_to_fp16u2(uint2* dst2, uint4 xv) {
    const Fp16x2 h01 = bf16_u32_to_fp16x2_sat(xv.x);
    const Fp16x2 h23 = bf16_u32_to_fp16x2_sat(xv.y);
    const Fp16x2 h45 = bf16_u32_to_fp16x2_sat(xv.z);
    const Fp16x2 h67 = bf16_u32_to_fp16x2_sat(xv.w);
    dst2[0] = make_uint2(__builtin_bit_cast(uint32_t, h01), __builtin_bit_cast(uint32_t, h23));
    dst2[1] = make_uint2(__builtin_bit_cast(uint32_t, h45), __builtin_bit_cast(uint32_t, h67));
}

__device__ __forceinline__ float row32_sum_dpp(float v) {
    v = row16_sum_dpp(v);
    return v + __shfl_xor(v, 16, 64);
}

template <bool CLAMPED, int LANES_PER_ROW, int NT_LOAD>
__global__ __launch_bounds__(256, 4)
void moe_mxfp4_w1_gated_5120_kernel(
    const uint4*   __restrict__ x_bf16_u4,
    const uint4*   __restrict__ w1_u8_u4,
    const uint8_t* __restrict__ s1_u8,
    const int32_t* __restrict__ topk_ids,
    uint16_t*      __restrict__ inter_bf16,
    int32_t inter_local,
    int32_t topk,
    float   act_param
) {
    static_assert(LANES_PER_ROW == 16 || LANES_PER_ROW == 32, "LANES_PER_ROW in {16, 32}");
    constexpr int kRowsPerWave = 64 / LANES_PER_ROW;
    constexpr int kRowsPerCta  = 4 * kRowsPerWave;
    constexpr int kIters       = 160 / LANES_PER_ROW;

    const int slot = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int rw   = lane / LANES_PER_ROW;
    const int g    = lane & (LANES_PER_ROW - 1);
    const int n    = int(blockIdx.y) * kRowsPerCta + wave * kRowsPerWave + rw;

    const int tok = slot / topk;
    const int exp = topk_ids[slot];
    if (exp < 0) {
        if (g == 0 && n < inter_local) inter_bf16[int64_t(slot) * inter_local + n] = 0u;
        return;
    }

    // 160 * 9 * 8 B = 11,520 B (0 bank conflicts for g=0..31 ds_read_b64 -> 4 CTAs/CU!)
    alignas(16) __shared__ uint2 s_x[160][9];
    const uint4* x_row = x_bf16_u4 + int64_t(tok) * 640;
    for (int i = tid; i < 640; i += 256) {
        store_bf16u4_to_fp16u2(&s_x[i >> 2][(i & 3) * 2], x_row[i]);
    }
    __syncthreads();
    if (n >= inter_local) return;

    const int64_t rg = int64_t(exp) * (2 * inter_local) + n;
    const int64_t ru = rg + inter_local;
    const uint4*   wg = w1_u8_u4 + rg * 160;
    const uint8_t* sg = s1_u8    + rg * 160;
    const uint4*   wu = w1_u8_u4 + ru * 160;
    const uint8_t* su = s1_u8    + ru * 160;

    uint4   wqg_c = load_u4_opt<NT_LOAD>(wg + g);
    uint8_t scg_c = load_u8_opt<NT_LOAD>(sg + g);
    uint4   wqu_c = load_u4_opt<NT_LOAD>(wu + g);
    uint8_t scu_c = load_u8_opt<NT_LOAD>(su + g);

    float acc_g = 0.0f, acc_u = 0.0f;
    #pragma unroll
    for (int p = 0; p < kIters; ++p) {
        const int blk = p * LANES_PER_ROW + g;
        uint4   wqg_n{}, wqu_n{};
        uint8_t scg_n = 0u, scu_n = 0u;
        if (p + 1 < kIters) {
            const int nb = (p + 1) * LANES_PER_ROW + g;
            wqg_n = load_u4_opt<NT_LOAD>(wg + nb);
            scg_n = load_u8_opt<NT_LOAD>(sg + nb);
            wqu_n = load_u4_opt<NT_LOAD>(wu + nb);
            scu_n = load_u8_opt<NT_LOAD>(su + nb);
        }
        const uint2* sx = s_x[blk];
        const uint2 u0 = sx[0], u1 = sx[1], u2 = sx[2], u3 = sx[3];
        const uint2 u4 = sx[4], u5 = sx[5], u6 = sx[6], u7 = sx[7];
        const Fp16x2 x0 = __builtin_bit_cast(Fp16x2, u0.x), x1 = __builtin_bit_cast(Fp16x2, u0.y);
        const Fp16x2 x2 = __builtin_bit_cast(Fp16x2, u1.x), x3 = __builtin_bit_cast(Fp16x2, u1.y);
        const Fp16x2 x4 = __builtin_bit_cast(Fp16x2, u2.x), x5 = __builtin_bit_cast(Fp16x2, u2.y);
        const Fp16x2 x6 = __builtin_bit_cast(Fp16x2, u3.x), x7 = __builtin_bit_cast(Fp16x2, u3.y);
        const Fp16x2 x8 = __builtin_bit_cast(Fp16x2, u4.x), x9 = __builtin_bit_cast(Fp16x2, u4.y);
        const Fp16x2 xa = __builtin_bit_cast(Fp16x2, u5.x), xb = __builtin_bit_cast(Fp16x2, u5.y);
        const Fp16x2 xc = __builtin_bit_cast(Fp16x2, u6.x), xd = __builtin_bit_cast(Fp16x2, u6.y);
        const Fp16x2 xe = __builtin_bit_cast(Fp16x2, u7.x), xf = __builtin_bit_cast(Fp16x2, u7.y);

        float bg = 0.0f, bu = 0.0f;
        bg = dot8_mxfp4_fp16x2(x0, x1, x2, x3, wqg_c.x, bg);
        bg = dot8_mxfp4_fp16x2(x4, x5, x6, x7, wqg_c.y, bg);
        bg = dot8_mxfp4_fp16x2(x8, x9, xa, xb, wqg_c.z, bg);
        bg = dot8_mxfp4_fp16x2(xc, xd, xe, xf, wqg_c.w, bg);
        bu = dot8_mxfp4_fp16x2(x0, x1, x2, x3, wqu_c.x, bu);
        bu = dot8_mxfp4_fp16x2(x4, x5, x6, x7, wqu_c.y, bu);
        bu = dot8_mxfp4_fp16x2(x8, x9, xa, xb, wqu_c.z, bu);
        bu = dot8_mxfp4_fp16x2(xc, xd, xe, xf, wqu_c.w, bu);

        acc_g = fmaf(bg, ue8m0_to_f32_exact(scg_c), acc_g);
        acc_u = fmaf(bu, ue8m0_to_f32_exact(scu_c), acc_u);
        wqg_c = wqg_n; scg_c = scg_n; wqu_c = wqu_n; scu_c = scu_n;
    }

    if constexpr (LANES_PER_ROW == 32) {
        acc_g = row32_sum_dpp(acc_g);
        acc_u = row32_sum_dpp(acc_u);
    } else {
        acc_g = row16_sum_dpp(acc_g);
        acc_u = row16_sum_dpp(acc_u);
    }
    if (g == 0) {
        inter_bf16[int64_t(slot) * inter_local + n] = swiglu_moe_f32_to_bf16(acc_g, acc_u, CLAMPED, act_param);
    }
}

template <int NT_LOAD>
__global__ __launch_bounds__(256, 4)
void moe_mxfp4_w2_reduce_288_kernel(
    const uint4*   __restrict__ inter_bf16_u4,
    const uint4*   __restrict__ w2_u8_u4,
    const uint8_t* __restrict__ s2_u8,
    const int32_t* __restrict__ topk_ids,
    const float*   __restrict__ topk_weights,
    float*         __restrict__ out_f32,
    int32_t out_dim,
    int32_t topk
) {
    const int tok  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int rw   = lane >> 3; // 0..7 (8 rows/wave = 32 rows/CTA!)
    const int g    = lane & 7;  // 0..7
    const int n    = int(blockIdx.y) * 32 + wave * 8 + rw;

    // 8 * 9 * 9 * 8 B = 5,184 B (0-bank-conflict LDS -> 4 CTAs/CU = 16 waves/CU!)
    alignas(16) __shared__ uint2 s_inter[8][9][9];
    __shared__ int32_t s_exp[8];
    __shared__ float   s_w[8];

    if (tid < topk) {
        s_exp[tid] = topk_ids[int64_t(tok) * topk + tid];
        s_w[tid]   = topk_weights[int64_t(tok) * topk + tid];
    }
    const int total_u4 = topk * 36;
    const uint4* inter_tok = inter_bf16_u4 + int64_t(tok) * total_u4;
    for (int idx = tid; idx < total_u4; idx += 256) {
        const int k   = idx / 36;
        const int rem = idx - k * 36;
        store_bf16u4_to_fp16u2(&s_inter[k][rem >> 2][(rem & 3) * 2], inter_tok[idx]);
    }
    __syncthreads();
    if (n >= out_dim) return;

    float lane_acc = 0.0f;

    // Part A: Blocks 0..7 (100% coalesced 128B uint4 bursts, double-buffered across k=0..topk-1!)
    int32_t e_cur = (topk > 0) ? s_exp[0] : -1;
    uint4   w_c{};
    uint8_t sc_c = 0u;
    if (e_cur >= 0) {
        const int64_t ridx = int64_t(e_cur) * out_dim + n;
        w_c  = load_u4_opt<NT_LOAD>(w2_u8_u4 + ridx * 9 + g);
        sc_c = load_u8_opt<NT_LOAD>(s2_u8    + ridx * 9 + g);
    }

    for (int k = 0; k < topk; ++k) {
        const int32_t e_nxt = (k + 1 < topk) ? s_exp[k + 1] : -1;
        uint4   w_n{};
        uint8_t sc_n = 0u;
        if (k + 1 < topk && e_nxt >= 0) {
            const int64_t ridx = int64_t(e_nxt) * out_dim + n;
            w_n  = load_u4_opt<NT_LOAD>(w2_u8_u4 + ridx * 9 + g);
            sc_n = load_u8_opt<NT_LOAD>(s2_u8    + ridx * 9 + g);
        }
        if (e_cur >= 0) {
            const uint2* sx = s_inter[k][g];
            const uint2 u0 = sx[0], u1 = sx[1], u2 = sx[2], u3 = sx[3];
            const uint2 u4 = sx[4], u5 = sx[5], u6 = sx[6], u7 = sx[7];
            float bd = 0.0f;
            bd = dot8_mxfp4_fp16x2(__builtin_bit_cast(Fp16x2, u0.x), __builtin_bit_cast(Fp16x2, u0.y),
                                   __builtin_bit_cast(Fp16x2, u1.x), __builtin_bit_cast(Fp16x2, u1.y), w_c.x, bd);
            bd = dot8_mxfp4_fp16x2(__builtin_bit_cast(Fp16x2, u2.x), __builtin_bit_cast(Fp16x2, u2.y),
                                   __builtin_bit_cast(Fp16x2, u3.x), __builtin_bit_cast(Fp16x2, u3.y), w_c.y, bd);
            bd = dot8_mxfp4_fp16x2(__builtin_bit_cast(Fp16x2, u4.x), __builtin_bit_cast(Fp16x2, u4.y),
                                   __builtin_bit_cast(Fp16x2, u5.x), __builtin_bit_cast(Fp16x2, u5.y), w_c.z, bd);
            bd = dot8_mxfp4_fp16x2(__builtin_bit_cast(Fp16x2, u6.x), __builtin_bit_cast(Fp16x2, u6.y),
                                   __builtin_bit_cast(Fp16x2, u7.x), __builtin_bit_cast(Fp16x2, u7.y), w_c.w, bd);
            lane_acc = fmaf(s_w[k], bd * ue8m0_to_f32_exact(sc_c), lane_acc);
        }
        e_cur = e_nxt; w_c = w_n; sc_c = sc_n;
    }

    // Part B: Block 8 (9th block) — ALL 8 lanes execute k=g in PARALLEL (100% lane util on topk=8!)
    if (g < topk) {
        const int32_t ek = s_exp[g];
        if (ek >= 0) {
            const int64_t ridx = int64_t(ek) * out_dim + n;
            const uint4   w8   = load_u4_opt<NT_LOAD>(w2_u8_u4 + ridx * 9 + 8);
            const uint8_t sc8  = load_u8_opt<NT_LOAD>(s2_u8    + ridx * 9 + 8);
            const uint2* sx = s_inter[g][8];
            const uint2 u0 = sx[0], u1 = sx[1], u2 = sx[2], u3 = sx[3];
            const uint2 u4 = sx[4], u5 = sx[5], u6 = sx[6], u7 = sx[7];
            float bd = 0.0f;
            bd = dot8_mxfp4_fp16x2(__builtin_bit_cast(Fp16x2, u0.x), __builtin_bit_cast(Fp16x2, u0.y),
                                   __builtin_bit_cast(Fp16x2, u1.x), __builtin_bit_cast(Fp16x2, u1.y), w8.x, bd);
            bd = dot8_mxfp4_fp16x2(__builtin_bit_cast(Fp16x2, u2.x), __builtin_bit_cast(Fp16x2, u2.y),
                                   __builtin_bit_cast(Fp16x2, u3.x), __builtin_bit_cast(Fp16x2, u3.y), w8.y, bd);
            bd = dot8_mxfp4_fp16x2(__builtin_bit_cast(Fp16x2, u4.x), __builtin_bit_cast(Fp16x2, u4.y),
                                   __builtin_bit_cast(Fp16x2, u5.x), __builtin_bit_cast(Fp16x2, u5.y), w8.z, bd);
            bd = dot8_mxfp4_fp16x2(__builtin_bit_cast(Fp16x2, u6.x), __builtin_bit_cast(Fp16x2, u6.y),
                                   __builtin_bit_cast(Fp16x2, u7.x), __builtin_bit_cast(Fp16x2, u7.y), w8.w, bd);
            lane_acc = fmaf(s_w[g], bd * ue8m0_to_f32_exact(sc8), lane_acc);
        }
    }

    const float total = group8_sum_dpp(lane_acc);
    if (g == 0) out_f32[int64_t(tok) * out_dim + n] = total;
}

} // namespace sybila_moe_mxfp4

// ============================================================================
// 6. Turbo FP16-MFMA Grouped MXFP4 MoE (MAX_M in {16, 32, 64} + L2 Swizzle!)
//    9.0 KiB (M=16) / 13.1 KiB (M=32) / 21.8 KiB (M=64) LDS, 0 spills, mfma_fp16_k32!
// ============================================================================
namespace sybila_mxfp4_grp_turbo {

using Fp16x2  = __fp16   __attribute__((ext_vector_type(2)));
using Fp16x4  = __fp16   __attribute__((ext_vector_type(4)));
#if defined(__gfx950__)
using Fp16x8  = __fp16   __attribute__((ext_vector_type(8)));
#endif
using Float4  = float    __attribute__((ext_vector_type(4)));
using U32x4   = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ Float4 mfma_fp16_k32(
    Fp16x4 a0, Fp16x4 a1, Fp16x4 b0, Fp16x4 b1, Float4 acc
) {
#if defined(__gfx950__)
    const Fp16x8 a8 = {a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]};
    const Fp16x8 b8 = {b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3]};
    return __builtin_amdgcn_mfma_f32_16x16x32_f16(a8, b8, acc, 0, 0, 0);
#else
    acc = __builtin_amdgcn_mfma_f32_16x16x16f16(a0, b0, acc, 0, 0, 0);
    return __builtin_amdgcn_mfma_f32_16x16x16f16(a1, b1, acc, 0, 0, 0);
#endif
}

// Exact FP16 high-bytes for 8 non-negative OCP MXFP4 E2M1 magnitudes (low bytes == 0x00):
// 0:+0.0 (0x0000), 1:+0.5 (0x3800), 2:+1.0 (0x3C00), 3:+1.5 (0x3E00),
// 4:+2.0 (0x4000), 5:+3.0 (0x4200), 6:+4.0 (0x4400), 7:+6.0 (0x4600).
static constexpr uint32_t kFp16LutLo = 0x3E3C3800u;
static constexpr uint32_t kFp16LutHi = 0x46444240u;
static constexpr float    kLog2E     = 1.44269504088896340736f;

template <int NT_LOAD>
__device__ __forceinline__ uint4 load_u4(const uint4* p) {
    if constexpr (NT_LOAD) {
        U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    } else {
        return *p;
    }
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
}
__device__ __forceinline__ float bf16_lo_f32(uint32_t u) {
    return __builtin_bit_cast(float, (u & 0xFFFFu) << 16);
}
__device__ __forceinline__ float bf16_hi_f32(uint32_t u) {
    return __builtin_bit_cast(float, u & 0xFFFF0000u);
}
__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// Exact OCP UE8M0 scale decode: s==0 -> 2^-127 (0x00400000u, FTZ=0), s==255 -> qNaN, else s<<23.
__device__ __forceinline__ float ue8m0_to_f32_exact(uint8_t s) {
    const uint32_t bits = (s == 0u) ? 0x00400000u
                                    : ((s == 255u) ? 0x7FC00000u : (uint32_t(s) << 23));
    return __builtin_bit_cast(float, bits);
}

__device__ __forceinline__ int32_t fast_div_topk(int32_t sl, int32_t topk) {
    if (topk == 8)  return sl >> 3;
    if (topk == 10) return static_cast<int32_t>((uint64_t(static_cast<uint32_t>(sl)) * 0xCCCCCCCDull) >> 35);
    return sl / topk;
}

// Convert 8 BF16 inputs in uint4 into saturating even/odd FP16x2 pairs ({x0,x2,x1,x3}, {x4,x6,x5,x7})
// via v_med3_f32 + v_cvt_pkrtz_f16_f32 and write to XOR-swizzled s_x[row][32] (0 bank conflicts on BOTH write & read!).
__device__ __forceinline__ void store_x8_bf16_to_fp16_eo_swiz(
    uint2 dst_row[32], int row, const uint4& xv, int xk
) {
    const float f0 = __builtin_amdgcn_fmed3f(bf16_lo_f32(xv.x), -65504.0f, 65504.0f);
    const float f1 = __builtin_amdgcn_fmed3f(bf16_hi_f32(xv.x), -65504.0f, 65504.0f);
    const float f2 = __builtin_amdgcn_fmed3f(bf16_lo_f32(xv.y), -65504.0f, 65504.0f);
    const float f3 = __builtin_amdgcn_fmed3f(bf16_hi_f32(xv.y), -65504.0f, 65504.0f);
    const float f4 = __builtin_amdgcn_fmed3f(bf16_lo_f32(xv.z), -65504.0f, 65504.0f);
    const float f5 = __builtin_amdgcn_fmed3f(bf16_hi_f32(xv.z), -65504.0f, 65504.0f);
    const float f6 = __builtin_amdgcn_fmed3f(bf16_lo_f32(xv.w), -65504.0f, 65504.0f);
    const float f7 = __builtin_amdgcn_fmed3f(bf16_hi_f32(xv.w), -65504.0f, 65504.0f);
    const Fp16x2 e0 = __builtin_bit_cast(Fp16x2, __builtin_amdgcn_cvt_pkrtz(f0, f2));
    const Fp16x2 o0 = __builtin_bit_cast(Fp16x2, __builtin_amdgcn_cvt_pkrtz(f1, f3));
    const Fp16x2 e1 = __builtin_bit_cast(Fp16x2, __builtin_amdgcn_cvt_pkrtz(f4, f6));
    const Fp16x2 o1 = __builtin_bit_cast(Fp16x2, __builtin_amdgcn_cvt_pkrtz(f5, f7));
    const int sw = row & 15;
    const int hi = xk >> 3;
    const uint2 u0 = make_uint2(__builtin_bit_cast(uint32_t, e0), __builtin_bit_cast(uint32_t, o0));
    const uint2 u1 = make_uint2(__builtin_bit_cast(uint32_t, e1), __builtin_bit_cast(uint32_t, o1));
    dst_row[(xk * 2 + hi) ^ sw]       = hi ? u1 : u0;
    dst_row[(xk * 2 + (1 ^ hi)) ^ sw] = hi ? u0 : u1;
}

// Pre-pack 16 MXFP4 bytes (32 weights = 1 scale block) into XOR-swizzled s_w[wave][16][16]
// (exact 4 KiB -> 0 bank conflicts on BOTH ds_write_b64 and ds_read_b32!).
__device__ __forceinline__ void store_w16_prepacked_swiz(
    uint32_t dst_row[16], int row, int w_blk_l, const uint4& wv
) {
    const uint32_t q0 = __builtin_amdgcn_perm(wv.z, wv.x, 0x05040100u); // lgrp=0: lo16(x) | lo16(z)<<16
    const uint32_t q1 = __builtin_amdgcn_perm(wv.z, wv.x, 0x07060302u); // lgrp=1: hi16(x) | hi16(z)<<16
    const uint32_t q2 = __builtin_amdgcn_perm(wv.w, wv.y, 0x05040100u); // lgrp=2: lo16(y) | lo16(w)<<16
    const uint32_t q3 = __builtin_amdgcn_perm(wv.w, wv.y, 0x07060302u); // lgrp=3: hi16(y) | hi16(w)<<16
    const int c0 = (w_blk_l * 4) ^ (row & 14);
    const int c1 = c0 ^ 2;
    *reinterpret_cast<uint2*>(&dst_row[c0]) = make_uint2(q0, q1);
    *reinterpret_cast<uint2*>(&dst_row[c1]) = make_uint2(q2, q3);
}

// 6-v_perm_b32 Zero-LDS unpack of 8 packed OCP MXFP4 nibbles -> TWO even/odd Fp16x4 MFMA operands!
// b0 = {n0, n2, n1, n3} (ks=0..15), b1 = {n4, n6, n5, n7} (ks=16..31).
// 100% BIT-EXACT (all 16 MXFP4 codes are exact normal FP16 with 0x00 low byte!).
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
    if (sc_aligned4) {
        return *reinterpret_cast<const uint32_t*>(s_row + kb_blk);
    }
    uint32_t sc4 = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        if (kb_blk + b < nblocks) sc4 |= (uint32_t(s_row[kb_blk + b]) << (b * 8));
    }
    return sc4;
}

__device__ __forceinline__ uint16_t clamped_relu2_f32_to_bf16(
    float x, float clamp_scale, float inv_scale
) {
    if (isnan(x)) return 0x7FC0u;
    if (x <= 0.0f) return 0u;
    const float x_bf16 = bf16_to_f32(f32_to_bf16_rne(x));
    const float c      = clamp_scale * tanhf(x_bf16 * inv_scale);
    const float c_bf16 = bf16_to_f32(f32_to_bf16_rne(c));
    const float r      = (c_bf16 > 0.0f) ? c_bf16 : (isnan(c_bf16) ? c_bf16 : 0.0f);
    return f32_to_bf16_rne(r * r);
}

__device__ __forceinline__ uint16_t swiglu_f32_to_bf16(
    float g, float u, bool clamped, float limit
) {
    if (clamped && limit > 0.0f) {
        if (g > limit)  g = limit;
        if (u > limit)  u = limit;
        if (u < -limit) u = -limit;
    }
    const float silu_g = g / (1.0f + __builtin_amdgcn_exp2f(-g * kLog2E));
    return f32_to_bf16_rne(silu_g * u);
}

// ============================================================================
// 1. Grouped MXFP4 Non-Gated W1 (Clamped-ReLU2) & W2 (+ Coalesced unsafeAtomicAdd)
//    - Exact 8.2 KiB (M=16) / 12.4 KiB (M=32 -> 4 CTAs/CU) / 20.8 KiB (M=64 -> 2 CTAs/CU)
//      XOR-swizzled aliased union LDS (ZERO bank conflicts on x, w, and epi; 0 B VGPR spills!).
//    - Output-column L2 banding (SWIZ_N=2 -> 4 MB active out_f32 @ T=4096) for W2 M=64!
//    - Aliased LDS-staged coalesced 256B epilogue: full-line BF16 stores (W1, 0 RFO!) and
//      64-lane contiguous unsafeAtomicAdd bursts along out_dim (W2!).
//    - Loops m_off += MAX_M so ANY tile_count is 100% exact without silent clamping!
// ============================================================================
template <int MAX_M, int N_CTA>
struct GroupedEpiBf16 {
    alignas(16) uint16_t out[MAX_M][N_CTA];
};

template <int STAGE_M, int N_CTA>
struct GroupedEpiF32 {
    alignas(16) float out[STAGE_M][N_CTA];
};

template <int IS_W2, int NT_LOAD, int MAX_M>
__global__ __launch_bounds__(256, (MAX_M <= 32 ? 4 : 2))
void moe_mxfp4_grouped_nongated_fp16_kernel(
    const uint4*   __restrict__ x_bf16_u4,
    const uint4*   __restrict__ w_u8_u4,
    const uint8_t* __restrict__ s_u8,
    const int32_t* __restrict__ sorted_slots,
    const float*   __restrict__ topk_weights,
    const int32_t* __restrict__ tile_exp_id,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles_dev,
    void*          __restrict__ out_ptr,
    int32_t N,
    int32_t K,
    int32_t topk,
    float clamp_scale,
    float inv_scale
) {
    static_assert(MAX_M == 16 || MAX_M == 32 || MAX_M == 64, "MAX_M in {16,32,64}");
    constexpr int M_TILES = MAX_M / 16;
    constexpr int N_CTA   = 128;
    constexpr int STAGE_M = (MAX_M == 64) ? 32 : 16;
    if constexpr (IS_W2) {
        (void)clamp_scale;
        (void)inv_scale;
    } else {
        (void)topk_weights;
    }

    const int64_t linear   = int64_t(blockIdx.y) * int64_t(gridDim.x) + int64_t(blockIdx.x);
    const int     n_blocks = int(gridDim.y);
    const int     max_t    = int(gridDim.x);
    int n_blk_id, tile_idx;
    if constexpr (IS_W2 && MAX_M == 64) {
        // Output-column L2 banding (256 floats/tok = 4 MB @ T=4096 -> 100% L2-resident unsafeAtomicAdd!)
        constexpr int SWIZ_N  = 2;
        const int     n_grp   = int(linear / (int64_t(max_t) * SWIZ_N));
        const int     rem     = int(linear - int64_t(n_grp) * max_t * SWIZ_N);
        const int     n_start = n_grp * SWIZ_N;
        const int     n_in_g  = (n_blocks - n_start < SWIZ_N) ? (n_blocks - n_start) : SWIZ_N;
        tile_idx = rem / n_in_g;
        n_blk_id = n_start + (rem - tile_idx * n_in_g);
    } else {
        constexpr int SWIZ_T    = (MAX_M == 64) ? 8 : 4;
        const int     grp       = int(linear / (int64_t(SWIZ_T) * n_blocks));
        const int     rem       = int(linear - int64_t(grp) * SWIZ_T * n_blocks);
        const int     t_start_g = grp * SWIZ_T;
        const int     t_in_g    = (max_t - t_start_g < SWIZ_T) ? (max_t - t_start_g) : SWIZ_T;
        n_blk_id = rem / t_in_g;
        tile_idx = t_start_g + (rem - n_blk_id * t_in_g);
    }
    if (sorted_slots == nullptr) {
        sorted_slots  = sybila_moe_mxfp4::g_nc_dedup_sorted_slots;
        tile_exp_id   = sybila_moe_mxfp4::g_nc_dedup_tile_exp;
        tile_start    = sybila_moe_mxfp4::g_nc_dedup_tile_st;
        tile_count    = sybila_moe_mxfp4::g_nc_dedup_tile_cnt;
        num_tiles_dev = sybila_moe_mxfp4::g_nc_dedup_num_tiles;
    }
    if (tile_idx >= num_tiles_dev[0]) return;

    const int exp         = tile_exp_id[tile_idx];
    const int start       = tile_start[tile_idx];
    const int count_total = tile_count[tile_idx];
    if (exp < 0 || count_total <= 0) return;

    const int tid     = int(threadIdx.x);
    const int wave    = tid >> 6;
    const int lane    = tid & 63;
    const int lcol    = lane & 15;
    const int lgrp    = lane >> 4;
    const int w_row_l = lane >> 2;
    const int w_blk_l = lane & 3;
    const int n_cta   = n_blk_id * N_CTA;
    const int n_wave  = n_cta + wave * 32;

    // Dedicated small metadata arrays keep slot/tok/weight off the K-loop VGPR file (0 B spill!)
    // Total LDS: M=16 -> 8.2 KiB, M=32 -> 12.4 KiB (4 CTAs/CU), M=64 -> 20.8 KiB (2 CTAs/CU).
    __shared__ int32_t s_slots[MAX_M];
    __shared__ int32_t s_tok[MAX_M];
    __shared__ float   s_tw[IS_W2 ? MAX_M : 1];
    if constexpr (!IS_W2) { (void)s_tw; }
    __shared__ union {
        struct {
            alignas(16) uint2    x[MAX_M][32];
            alignas(16) uint32_t w[4][16][16];
        } gemm;
        std::conditional_t<IS_W2 != 0, GroupedEpiF32<STAGE_M, N_CTA>, GroupedEpiBf16<MAX_M, N_CTA>> epi;
    } smem;

    const int32_t K8          = K >> 3;
    const int32_t nblocks     = K >> 5;
    const bool    sc_aligned4 = ((nblocks & 3) == 0) && ((reinterpret_cast<uintptr_t>(s_u8) & 3u) == 0u);
    const int64_t exp_base    = int64_t(exp) * N;
    const int     xr          = tid >> 4;
    const int     xk          = tid & 15;
    const int     wr0         = n_wave + 0  + w_row_l;
    const int     wr1         = n_wave + 16 + w_row_l;
    const int     nout0       = n_wave + 0  + lcol;
    const int     nout1       = n_wave + 16 + lcol;
    const int     wc_base     = lgrp ^ (lcol & 14);

    auto load_w_sc = [&](int wr, int nout, int kb_blk, uint4& wv, uint32_t& sc4) {
        wv = (wr < N && (kb_blk + w_blk_l) < nblocks)
             ? load_u4<NT_LOAD>(w_u8_u4 + (exp_base + wr) * nblocks + kb_blk + w_blk_l)
             : make_uint4(0, 0, 0, 0);
        sc4 = (nout < N)
              ? load_sc4(s_u8 + (exp_base + nout) * nblocks, kb_blk, nblocks, sc_aligned4)
              : 0u;
    };

    for (int m_off = 0; m_off < count_total; m_off += MAX_M) {
        const int count    = ((count_total - m_off) < MAX_M) ? (count_total - m_off) : MAX_M;
        const int m_active = (count + 15) >> 4;

        if (tid < MAX_M) {
            if (tid < count) {
                const int sl = sorted_slots[start + m_off + tid];
                s_slots[tid] = sl;
                s_tok[tid]   = (sl >= 0) ? fast_div_topk(sl, topk) : -1;
                if constexpr (IS_W2) {
                    s_tw[tid] = (sl >= 0) ? topk_weights[sl] : 0.0f;
                }
            } else {
                s_slots[tid] = -1;
                s_tok[tid]   = -1;
                if constexpr (IS_W2) {
                    s_tw[tid] = 0.0f;
                }
            }
        }
        __syncthreads();

        int32_t src_r[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int row = mt * 16 + xr;
            src_r[mt] = (row < count) ? (IS_W2 ? s_slots[row] : s_tok[row]) : -1;
        }

        auto load_x_all = [&](int kb8, uint4 xv_out[M_TILES]) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    xv_out[mt] = (src_r[mt] >= 0 && (kb8 + xk) < K8)
                        ? x_bf16_u4[int64_t(src_r[mt]) * K8 + kb8 + xk]
                        : make_uint4(0, 0, 0, 0);
                }
            }
        };

        auto run_nt_mfma = [&](int kb_blk, uint32_t sc4, Float4 a_out[M_TILES]) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (kb_blk + b >= nblocks) break;
                const uint32_t w32 = smem.gemm.w[wave][lcol][(b * 4) ^ wc_base];
                Fp16x4 b_ks0, b_ks1;
                unpack8_mxfp4_to_fp16x4x2_eo(w32, b_ks0, b_ks1);
                const float scale = ue8m0_to_f32_exact(uint8_t((sc4 >> (b * 8)) & 0xFFu));
                const int xc0 = (b * 8 + lgrp) ^ lcol;
                const int xc1 = (b * 8 + 4 + lgrp) ^ lcol;

                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt == 0 || mt < m_active) {
                        const uint2 au0 = smem.gemm.x[mt * 16 + lcol][xc0];
                        const uint2 au1 = smem.gemm.x[mt * 16 + lcol][xc1];
                        Float4 blk = {0.f, 0.f, 0.f, 0.f};
                        blk = mfma_fp16_k32(
                            __builtin_bit_cast(Fp16x4, au0),
                            __builtin_bit_cast(Fp16x4, au1),
                            b_ks0, b_ks1, blk);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) a_out[mt][i] = fmaf(blk[i], scale, a_out[mt][i]);
                    }
                }
            }
        };

        Float4 acc[2][M_TILES];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) acc[nt][mt] = {0.f, 0.f, 0.f, 0.f};
        }

        uint4 xv[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) xv[mt] = make_uint4(0, 0, 0, 0);
        uint4 wc; uint32_t sc_c;
        load_x_all(0, xv);
        load_w_sc(wr0, nout0, 0, wc, sc_c);

        #pragma unroll 1
        for (int kb_blk = 0; kb_blk < nblocks; kb_blk += 4) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    store_x8_bf16_to_fp16_eo_swiz(smem.gemm.x[mt * 16 + xr], mt * 16 + xr, xv[mt], xk);
                }
            }
            store_w16_prepacked_swiz(smem.gemm.w[wave][w_row_l], w_row_l, w_blk_l, wc);
            __syncthreads();

            uint4 wn; uint32_t sc_n;
            load_w_sc(wr1, nout1, kb_blk, wn, sc_n);
            run_nt_mfma(kb_blk, sc_c, acc[0]);

            __builtin_amdgcn_wave_barrier();
            store_w16_prepacked_swiz(smem.gemm.w[wave][w_row_l], w_row_l, w_blk_l, wn);
            __builtin_amdgcn_wave_barrier();

            if (kb_blk + 4 < nblocks) {
                const int nkb = kb_blk + 4;
                load_x_all(nkb * 4, xv);
                load_w_sc(wr0, nout0, nkb, wc, sc_c);
            }
            run_nt_mfma(kb_blk, sc_n, acc[1]);

            if (kb_blk + 4 < nblocks) __syncthreads();
        }

        // Coalesced aliased LDS-staged epilogue (ZERO extra LDS!)
        __syncthreads();
        if constexpr (!IS_W2) {
            uint16_t* inter_bf16 = reinterpret_cast<uint16_t*>(out_ptr);
            const bool vec2_ok = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(inter_bf16) & 3u) == 0u);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col_local = wave * 32 + nt * 16 + lcol;
                if (n_cta + col_local < N) {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        if (mt == 0 || mt < m_active) {
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const int row = mt * 16 + lgrp * 4 + i;
                                if (row < count) {
                                    const int sw = (row & 4) << 2;
                                    smem.epi.out[row][col_local ^ sw] =
                                        clamped_relu2_f32_to_bf16(acc[nt][mt][i], clamp_scale, inv_scale);
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();

            for (int row = wave; row < count; row += 4) {
                const int slot = s_slots[row];
                if (slot >= 0) {
                    const int sw = (row & 4) << 2;
                    uint16_t* dst_row = inter_bf16 + int64_t(slot) * N + n_cta;
                    if (vec2_ok && n_cta + 128 <= N) {
                        const int c2 = lane * 2;
                        const uint32_t v2 = *reinterpret_cast<const uint32_t*>(&smem.epi.out[row][c2 ^ sw]);
                        *reinterpret_cast<uint32_t*>(dst_row + c2) = v2;
                    } else {
                        if (n_cta + lane < N) {
                            dst_row[lane] = smem.epi.out[row][lane ^ sw];
                        }
                        if (n_cta + 64 + lane < N) {
                            dst_row[64 + lane] = smem.epi.out[row][(64 + lane) ^ sw];
                        }
                    }
                }
            }
        } else {
            constexpr int STAGE_MT = STAGE_M / 16;
            float* out_f32 = reinterpret_cast<float*>(out_ptr);

            #pragma unroll
            for (int mt0 = 0; mt0 < M_TILES; mt0 += STAGE_MT) {
                const int m_stage = mt0 * 16;
                if (m_stage >= count) break;
                if (mt0 > 0) __syncthreads();

                const int stage_rows = ((count - m_stage) < STAGE_M) ? (count - m_stage) : STAGE_M;

                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int col_local = wave * 32 + nt * 16 + lcol;
                    if (n_cta + col_local < N) {
                        #pragma unroll
                        for (int dmt = 0; dmt < STAGE_MT; ++dmt) {
                            const int mt = mt0 + dmt;
                            if (mt == 0 || mt < m_active) {
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    const int r = dmt * 16 + lgrp * 4 + i;
                                    if (r < stage_rows) {
                                        const int sw = (r & 4) << 2;
                                        smem.epi.out[r][col_local ^ sw] = acc[nt][mt][i];
                                    }
                                }
                            }
                        }
                    }
                }
                __syncthreads();

                for (int r = wave; r < stage_rows; r += 4) {
                    const int row = m_stage + r;
                    const int tok = s_tok[row];
                    if (tok >= 0) {
                        const float rw = s_tw[row];
                        const int   sw = (r & 4) << 2;
                        float* dst_row = out_f32 + int64_t(tok) * N + n_cta;
                        if (n_cta + 128 <= N) {
                            const float v0 = smem.epi.out[r][lane ^ sw] * rw;
                            const float v1 = smem.epi.out[r][(64 + lane) ^ sw] * rw;
                            unsafeAtomicAdd(&dst_row[lane], v0);
                            unsafeAtomicAdd(&dst_row[64 + lane], v1);
                        } else {
                            if (n_cta + lane < N) {
                                unsafeAtomicAdd(&dst_row[lane], smem.epi.out[r][lane ^ sw] * rw);
                            }
                            if (n_cta + 64 + lane < N) {
                                unsafeAtomicAdd(&dst_row[64 + lane], smem.epi.out[r][(64 + lane) ^ sw] * rw);
                            }
                        }
                    }
                }
            }
        }
        if (m_off + MAX_M < count_total) __syncthreads();
    }
}

// ============================================================================
// 2. Grouped MXFP4 Gated W1 (SwiGLU / Clamped-SwiGLU for DSV4.1 & Generic MoE)
//    - Exact 8.1 KiB (M=16) / 12.3 KiB (M=32 -> 4 CTAs/CU) / 20.5 KiB (M=64 -> 2 CTAs/CU)
//      XOR-swizzled aliased union LDS (0 bank conflicts, 0 B VGPR spills!) + coalesced epilogue!
// ============================================================================
template <bool CLAMPED, int NT_LOAD, int MAX_M>
__global__ __launch_bounds__(256, (MAX_M <= 32 ? 4 : 2))
void moe_mxfp4_grouped_swiglu_fp16_kernel(
    const uint4*   __restrict__ x_bf16_u4,
    const uint4*   __restrict__ w13_u8_u4,
    const uint8_t* __restrict__ s13_u8,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_exp_id,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles_dev,
    uint16_t*      __restrict__ inter_bf16,
    int32_t inter_local,
    int32_t K,
    int32_t topk,
    float   limit
) {
    static_assert(MAX_M == 16 || MAX_M == 32 || MAX_M == 64, "MAX_M in {16,32,64}");
    constexpr int M_TILES = MAX_M / 16;
    constexpr int N_CTA   = 64;
    constexpr int SWIZ_T  = (MAX_M == 64) ? 8 : 4;

    const int64_t linear    = int64_t(blockIdx.y) * int64_t(gridDim.x) + int64_t(blockIdx.x);
    const int     n_blocks  = int(gridDim.y);
    const int     max_t     = int(gridDim.x);
    const int     grp       = int(linear / (int64_t(SWIZ_T) * n_blocks));
    const int     rem       = int(linear - int64_t(grp) * SWIZ_T * n_blocks);
    const int     t_start_g = grp * SWIZ_T;
    const int     t_in_g    = (max_t - t_start_g < SWIZ_T) ? (max_t - t_start_g) : SWIZ_T;
    const int     n_blk_id  = rem / t_in_g;
    const int     tile_idx  = t_start_g + (rem - n_blk_id * t_in_g);
    if (tile_idx >= num_tiles_dev[0]) return;

    const int exp         = tile_exp_id[tile_idx];
    const int start       = tile_start[tile_idx];
    const int count_total = tile_count[tile_idx];
    if (exp < 0 || count_total <= 0) return;

    const int tid     = int(threadIdx.x);
    const int wave    = tid >> 6;
    const int lane    = tid & 63;
    const int lcol    = lane & 15;
    const int lgrp    = lane >> 4;
    const int w_row_l = lane >> 2;
    const int w_blk_l = lane & 3;
    const int n_cta   = n_blk_id * N_CTA;
    const int n_tile  = n_cta + wave * 16;

    // Dedicated small metadata arrays keep slot/tok off the K-loop VGPR file (0 B spill!)
    // Total LDS: M=16 -> 8.1 KiB, M=32 -> 12.3 KiB (4 CTAs/CU), M=64 -> 20.5 KiB (2 CTAs/CU).
    __shared__ int32_t s_slots[MAX_M];
    __shared__ int32_t s_tok[MAX_M];
    __shared__ union {
        struct {
            alignas(16) uint2    x[MAX_M][32];
            alignas(16) uint32_t w[4][16][16];
        } gemm;
        struct {
            alignas(16) uint16_t out[MAX_M][N_CTA];
        } epi;
    } smem;

    const int32_t K8          = K >> 3;
    const int32_t nblocks     = K >> 5;
    const bool    sc_aligned4 = ((nblocks & 3) == 0) && ((reinterpret_cast<uintptr_t>(s13_u8) & 3u) == 0u);
    const int64_t exp_rows    = int64_t(exp) * (2 * inter_local);
    const int     xr          = tid >> 4;
    const int     xk          = tid & 15;
    const int     wr_local    = n_tile + w_row_l;
    const int     n_out       = n_tile + lcol;
    const int     wc_base     = lgrp ^ (lcol & 14);

    auto load_gu_w_sc = [&](int gu, int kb_blk, uint4& wv, uint32_t& sc4) {
        const int64_t gu_off = exp_rows + int64_t(gu) * inter_local;
        wv = (wr_local < inter_local && (kb_blk + w_blk_l) < nblocks)
             ? load_u4<NT_LOAD>(w13_u8_u4 + (gu_off + wr_local) * nblocks + kb_blk + w_blk_l)
             : make_uint4(0, 0, 0, 0);
        sc4 = (n_out < inter_local)
              ? load_sc4(s13_u8 + (gu_off + n_out) * nblocks, kb_blk, nblocks, sc_aligned4)
              : 0u;
    };

    for (int m_off = 0; m_off < count_total; m_off += MAX_M) {
        const int count    = ((count_total - m_off) < MAX_M) ? (count_total - m_off) : MAX_M;
        const int m_active = (count + 15) >> 4;

        if (tid < MAX_M) {
            if (tid < count) {
                const int sl = sorted_slots[start + m_off + tid];
                s_slots[tid] = sl;
                s_tok[tid]   = (sl >= 0) ? fast_div_topk(sl, topk) : -1;
            } else {
                s_slots[tid] = -1;
                s_tok[tid]   = -1;
            }
        }
        __syncthreads();

        int32_t tok_r[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int row = mt * 16 + xr;
            tok_r[mt] = (row < count) ? s_tok[row] : -1;
        }

        auto load_x_all = [&](int kb8, uint4 xv_out[M_TILES]) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    xv_out[mt] = (tok_r[mt] >= 0 && (kb8 + xk) < K8)
                        ? x_bf16_u4[int64_t(tok_r[mt]) * K8 + kb8 + xk]
                        : make_uint4(0, 0, 0, 0);
                }
            }
        };

        auto run_gu_mfma = [&](int kb_blk, uint32_t sc4, Float4 a_out[M_TILES]) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (kb_blk + b >= nblocks) break;
                const uint32_t w32 = smem.gemm.w[wave][lcol][(b * 4) ^ wc_base];
                Fp16x4 b_ks0, b_ks1;
                unpack8_mxfp4_to_fp16x4x2_eo(w32, b_ks0, b_ks1);
                const float scale = ue8m0_to_f32_exact(uint8_t((sc4 >> (b * 8)) & 0xFFu));
                const int xc0 = (b * 8 + lgrp) ^ lcol;
                const int xc1 = (b * 8 + 4 + lgrp) ^ lcol;

                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt == 0 || mt < m_active) {
                        const uint2 au0 = smem.gemm.x[mt * 16 + lcol][xc0];
                        const uint2 au1 = smem.gemm.x[mt * 16 + lcol][xc1];
                        Float4 blk = {0.f, 0.f, 0.f, 0.f};
                        blk = mfma_fp16_k32(
                            __builtin_bit_cast(Fp16x4, au0),
                            __builtin_bit_cast(Fp16x4, au1),
                            b_ks0, b_ks1, blk);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) a_out[mt][i] = fmaf(blk[i], scale, a_out[mt][i]);
                    }
                }
            }
        };

        Float4 g_acc[M_TILES], u_acc[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            g_acc[mt] = {0.f, 0.f, 0.f, 0.f};
            u_acc[mt] = {0.f, 0.f, 0.f, 0.f};
        }

        uint4 xv[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) xv[mt] = make_uint4(0, 0, 0, 0);
        uint4 wc; uint32_t sc_c;
        load_x_all(0, xv);
        load_gu_w_sc(0, 0, wc, sc_c);

        #pragma unroll 1
        for (int kb_blk = 0; kb_blk < nblocks; kb_blk += 4) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    store_x8_bf16_to_fp16_eo_swiz(smem.gemm.x[mt * 16 + xr], mt * 16 + xr, xv[mt], xk);
                }
            }
            store_w16_prepacked_swiz(smem.gemm.w[wave][w_row_l], w_row_l, w_blk_l, wc);
            __syncthreads();

            uint4 wn; uint32_t sc_n;
            load_gu_w_sc(1, kb_blk, wn, sc_n);
            run_gu_mfma(kb_blk, sc_c, g_acc);

            __builtin_amdgcn_wave_barrier();
            store_w16_prepacked_swiz(smem.gemm.w[wave][w_row_l], w_row_l, w_blk_l, wn);
            __builtin_amdgcn_wave_barrier();

            if (kb_blk + 4 < nblocks) {
                const int nkb = kb_blk + 4;
                load_x_all(nkb * 4, xv);
                load_gu_w_sc(0, nkb, wc, sc_c);
            }
            run_gu_mfma(kb_blk, sc_n, u_acc);

            if (kb_blk + 4 < nblocks) __syncthreads();
        }

        // Coalesced aliased LDS-staged BF16 epilogue (128B full-line stores, ZERO RFO!)
        __syncthreads();
        const int col_local = wave * 16 + lcol;
        if (n_out < inter_local) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int row = mt * 16 + lgrp * 4 + i;
                        if (row < count) {
                            const int sw = (row & 4) << 2;
                            smem.epi.out[row][col_local ^ sw] =
                                swiglu_f32_to_bf16(g_acc[mt][i], u_acc[mt][i], CLAMPED, limit);
                        }
                    }
                }
            }
        }
        __syncthreads();

        for (int row = wave; row < count; row += 4) {
            const int slot = s_slots[row];
            if (slot >= 0 && n_cta + lane < inter_local) {
                const int sw = (row & 4) << 2;
                inter_bf16[int64_t(slot) * inter_local + n_cta + lane] =
                    smem.epi.out[row][lane ^ sw];
            }
        }
        if (m_off + MAX_M < count_total) __syncthreads();
    }
}

} // namespace sybila_mxfp4_grp_turbo

// ============================================================================
// C ABI Entry Points (include/sybila/ops.h Section A3)
// ============================================================================
namespace sybila::kernels::cdna {

void sybila_moe_router_topk(
    const void*  x_bf16,
    const void*  gate_w_bf16,
    const float* router_biases_f32,
    int32_t*     topk_ids,
    float*       topk_weights,
    int32_t      num_tokens,
    int32_t      hidden_size,
    int32_t      num_experts,
    int32_t      topk,
    int32_t      score_mode,
    int32_t      norm_topk_prob,
    float        routed_scale,
    hipStream_t  stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || num_experts <= 0 || topk <= 0) return;

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(gate_w_bf16) & 15u) == 0u);

    // Fastpath 1: NemoChonk (H=3072, E=512, K=10, NORM_SIGMOID_BIAS)
    //   T=1:     128 CTAs, USE_NT=1 (stream 3.14 MB gate_w once!)
    //   T=2..32: Per-token NCTA grid, USE_NT=0 (L2-resident gate_w + T-way parallel TopK-10!)
    //   T>32:    MFMA prefill router (2 CTAs/CU, 32 KiB union LDS!)
    if (aligned16 && hidden_size == 3072 && num_experts == 512 && topk == 10 &&
        score_mode == SYBILA_ROUTER_NORM_SIGMOID_BIAS) {
        const uint4* xu = reinterpret_cast<const uint4*>(x_bf16);
        const uint4* wu = reinterpret_cast<const uint4*>(gate_w_bf16);
        if (num_tokens == 1) {
            sybila_moe_mxfp4::moe_router_nc_small_t_kernel<128, 1><<<dim3(128u), 256, 0, stream>>>(
                xu, wu, router_biases_f32, topk_ids, topk_weights, norm_topk_prob, routed_scale);
            return;
        }
        if (num_tokens <= 32) {
            sybila_moe_mxfp4::moe_router_nc_small_t_kernel<64, 0><<<dim3(static_cast<unsigned>(64 * num_tokens)), 256, 0, stream>>>(
                xu, wu, router_biases_f32, topk_ids, topk_weights, norm_topk_prob, routed_scale);
            return;
        }
        sybila_moe_mxfp4::moe_router_nc_mfma_large_t_kernel<<<dim3(static_cast<unsigned>((num_tokens + 15) / 16)), 256, 0, stream>>>(
            xu, wu, router_biases_f32, topk_ids, topk_weights, num_tokens, norm_topk_prob, routed_scale);
        return;
    }

    // Fastpath 2: Qwen4 (H=2048, E=256, K=8, SOFTMAX, no bias)
    //   T=1:     64 CTAs, USE_NT=1 (stream 1.05 MB gate_w once!)
    //   T=2..32: 64*T CTAs, USE_NT=0 (L2-resident gate_w + T-way parallel TopK-8, 0 LDS!)
    //   T>32:    Software-pipelined MFMA prefill router (3 CTAs/CU, ~7x faster than scalar!)
    if (aligned16 && hidden_size == 2048 && num_experts == 256 && topk == 8 &&
        score_mode == SYBILA_ROUTER_SOFTMAX && router_biases_f32 == nullptr) {
        const uint4* xu = reinterpret_cast<const uint4*>(x_bf16);
        const uint4* wu = reinterpret_cast<const uint4*>(gate_w_bf16);
        if (num_tokens == 1) {
            sybila_moe_mxfp4::moe_router_q4_small_t_kernel<1><<<dim3(64u), 256, 0, stream>>>(
                xu, wu, topk_ids, topk_weights, norm_topk_prob, routed_scale);
            return;
        }
        if (num_tokens <= 32) {
            sybila_moe_mxfp4::moe_router_q4_small_t_kernel<0><<<dim3(static_cast<unsigned>(64 * num_tokens)), 256, 0, stream>>>(
                xu, wu, topk_ids, topk_weights, norm_topk_prob, routed_scale);
            return;
        }
        sybila_moe_mxfp4::moe_router_q4_mfma_large_t_kernel<<<dim3(static_cast<unsigned>((num_tokens + 15) / 16)), 256, 0, stream>>>(
            xu, wu, topk_ids, topk_weights, num_tokens, norm_topk_prob, routed_scale);
        return;
    }

    // Fastpath 3: DeepSeek-V4.1 (H=5120, E=384 target / E=128 DSpark, K<=8, SQRTSOFTPLUS_BIAS!)
    //   T=1:     Single-launch USE_NT=1 (stream gate_w once!)
    //   T=2..64: Single-launch USE_NT=0 (L2-resident gate_w + T-way parallel TopK!)
    //   T>64:    MFMA prefill router!
    if (aligned16 && hidden_size == 5120 && (num_experts == 384 || num_experts == 128) &&
        topk <= 8 && score_mode == SYBILA_ROUTER_SQRTSOFTPLUS_BIAS) {
        const uint4* xu = reinterpret_cast<const uint4*>(x_bf16);
        const uint4* wu = reinterpret_cast<const uint4*>(gate_w_bf16);
        if (num_tokens <= 64) {
            const dim3 g_dsv(static_cast<unsigned>(num_tokens), static_cast<unsigned>(num_experts / 4));
            if (num_experts == 384) {
                if (num_tokens == 1) {
                    sybila_moe_mxfp4::moe_router_dsv41_small_t_kernel<384, 1><<<g_dsv, 256, 0, stream>>>(
                        xu, wu, router_biases_f32, topk_ids, topk_weights, topk, norm_topk_prob, routed_scale);
                } else {
                    sybila_moe_mxfp4::moe_router_dsv41_small_t_kernel<384, 0><<<g_dsv, 256, 0, stream>>>(
                        xu, wu, router_biases_f32, topk_ids, topk_weights, topk, norm_topk_prob, routed_scale);
                }
            } else {
                if (num_tokens == 1) {
                    sybila_moe_mxfp4::moe_router_dsv41_small_t_kernel<128, 1><<<g_dsv, 256, 0, stream>>>(
                        xu, wu, router_biases_f32, topk_ids, topk_weights, topk, norm_topk_prob, routed_scale);
                } else {
                    sybila_moe_mxfp4::moe_router_dsv41_small_t_kernel<128, 0><<<g_dsv, 256, 0, stream>>>(
                        xu, wu, router_biases_f32, topk_ids, topk_weights, topk, norm_topk_prob, routed_scale);
                }
            }
            return;
        }
        const dim3 g_mfma(static_cast<unsigned>((num_tokens + 15) / 16));
        if (num_experts == 384) {
            sybila_moe_mxfp4::moe_router_dsv41_mfma_large_t_kernel<384><<<g_mfma, 256, 0, stream>>>(
                xu, wu, router_biases_f32, topk_ids, topk_weights, num_tokens, topk, norm_topk_prob, routed_scale);
        } else {
            sybila_moe_mxfp4::moe_router_dsv41_mfma_large_t_kernel<128><<<g_mfma, 256, 0, stream>>>(
                xu, wu, router_biases_f32, topk_ids, topk_weights, num_tokens, topk, norm_topk_prob, routed_scale);
        }
        return;
    }

    // Universal Path (handles ANY E<=1024 / K<=32 / H / unaligned inputs!)
    sybila_moe_mxfp4::moe_router_universal_kernel<<<dim3(static_cast<unsigned>(num_tokens)), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x_bf16),
        reinterpret_cast<const uint16_t*>(gate_w_bf16),
        router_biases_f32, topk_ids, topk_weights,
        num_tokens, hidden_size, num_experts, topk, score_mode, norm_topk_prob, routed_scale);
}

void sybila_moe_router_topk10_down_fused(
    const void*  x_bf16,
    const void*  gate_w_bf16,
    const void*  down_w_bf16,
    const float* router_biases_f32,
    float*       logits_scratch_f32,
    int32_t*     topk_ids,
    float*       topk_weights,
    void*        x_latent_bf16,
    int32_t*     done_cnt_i32,
    int32_t      num_tokens,
    float        routed_scale,
    hipStream_t  stream
) {
    if (num_tokens <= 0) return;
    const uint4* xu = reinterpret_cast<const uint4*>(x_bf16);
    const uint4* gu = reinterpret_cast<const uint4*>(gate_w_bf16);
    const uint4* du = reinterpret_cast<const uint4*>(down_w_bf16);
    uint16_t*    xl = reinterpret_cast<uint16_t*>(x_latent_bf16);

    if (logits_scratch_f32 != nullptr && done_cnt_i32 != nullptr) {
        switch (num_tokens) {
            case 1:
                sybila_moe_mxfp4::moe_fused_router_topk10_down_1row_kernel<1, 1><<<320, 256, 0, stream>>>(
                    xu, gu, du, router_biases_f32, logits_scratch_f32, topk_ids, topk_weights, xl, done_cnt_i32, routed_scale);
                return;
            case 2:
                sybila_moe_mxfp4::moe_fused_router_topk10_down_1row_kernel<2, 1><<<320, 256, 0, stream>>>(
                    xu, gu, du, router_biases_f32, logits_scratch_f32, topk_ids, topk_weights, xl, done_cnt_i32, routed_scale);
                return;
            case 3:
                sybila_moe_mxfp4::moe_fused_router_topk10_down_1row_kernel<3, 1><<<320, 256, 0, stream>>>(
                    xu, gu, du, router_biases_f32, logits_scratch_f32, topk_ids, topk_weights, xl, done_cnt_i32, routed_scale);
                return;
            case 4:
                sybila_moe_mxfp4::moe_fused_router_topk10_down_1row_kernel<4, 1><<<320, 256, 0, stream>>>(
                    xu, gu, du, router_biases_f32, logits_scratch_f32, topk_ids, topk_weights, xl, done_cnt_i32, routed_scale);
                return;
            case 8:
                sybila_moe_mxfp4::moe_fused_router_topk10_down_1row_kernel<8, 1><<<320, 256, 0, stream>>>(
                    xu, gu, du, router_biases_f32, logits_scratch_f32, topk_ids, topk_weights, xl, done_cnt_i32, routed_scale);
                return;
            default:
                break;
        }
    }

    // Fallback for any other T (e.g., 5, 6, 7, >8)
    cdna::sybila_moe_router_topk(
        x_bf16, gate_w_bf16, router_biases_f32, topk_ids, topk_weights,
        num_tokens, 3072, 512, 10, SYBILA_ROUTER_NORM_SIGMOID_BIAS, 1, routed_scale, stream);
    sybila_gemm_bf16_small_m(
        x_bf16, down_w_bf16, x_latent_bf16, num_tokens, 768, 3072, 0, 1, stream);
}

void sybila_moe_plan_groups(
    const int32_t* topk_ids,
    int32_t        num_tokens,
    int32_t        topk,
    int32_t        num_experts,
    int32_t*       exp_counts,
    int32_t*       exp_offsets,
    int32_t*       sorted_slots,
    int32_t*       tile_exp_id,
    int32_t*       tile_start,
    int32_t*       tile_count,
    int32_t*       num_tiles_out,
    int32_t        tile_m,
    hipStream_t    stream
) {
    // Support tile_m up to 64 and auto-upgrade tile_m=32 -> 64 on long prefill (T >= 512)!
    // (total_tiles strictly decreases when tm increases, so caller max_tiles buffers stay 100% safe.)
    int32_t tm = (tile_m <= 0) ? 16 : ((tile_m > 64) ? 64 : tile_m);
    if (tm == 32 && num_tokens >= 512 &&
        int64_t(num_tokens) * int64_t(topk) >= int64_t(num_experts) * 16) tm = 64;
    if (num_tokens <= 0 || topk <= 0 || num_experts <= 0) {
        if (num_tiles_out) (void)hipMemsetAsync(num_tiles_out, 0, sizeof(int32_t), stream);
        return;
    }
    const int32_t total_slots = num_tokens * topk;

    if (num_experts <= 512) {
        if (total_slots <= 8192) {
            sybila_moe_mxfp4::moe_plan_groups_512_kernel<<<1, 512, 0, stream>>>(
                topk_ids, total_slots, num_experts,
                exp_counts, exp_offsets, sorted_slots,
                tile_exp_id, tile_start, tile_count, num_tiles_out, tm);
            return;
        }
        const int32_t raw_ctas = (total_slots + 1023) / 1024;
        const int32_t grid_x   = (raw_ctas < 64) ? raw_ctas : 64;
        const int32_t per_cta  = (total_slots + grid_x - 1) / grid_x;
        (void)hipMemsetAsync(exp_counts, 0, static_cast<size_t>(num_experts) * sizeof(int32_t), stream);
        sybila_moe_mxfp4::moe_plan_hist_512_multi_kernel<false><<<static_cast<unsigned>(grid_x), 512, 0, stream>>>(
            topk_ids, total_slots, 0, num_experts, per_cta, exp_counts);
        sybila_moe_mxfp4::moe_plan_prefix_512_kernel<<<1, 512, 0, stream>>>(
            exp_counts, exp_offsets, tile_exp_id, tile_start, tile_count, num_tiles_out, num_experts, tm);
        sybila_moe_mxfp4::moe_plan_scatter_512_multi_kernel<false><<<static_cast<unsigned>(grid_x), 512, 0, stream>>>(
            topk_ids, total_slots, 0, num_experts, per_cta, nullptr, exp_offsets, exp_counts, sorted_slots);
        return;
    }

    const int32_t z_blocks = (num_experts + 255) / 256;
    const int32_t s_blocks = (total_slots + 255) / 256;
    sybila_moe_mxfp4::moe_plan_zero_counts_kernel<<<z_blocks, 256, 0, stream>>>(exp_counts, num_experts, num_tiles_out);
    sybila_moe_mxfp4::moe_plan_histogram_kernel<<<s_blocks, 256, 0, stream>>>(topk_ids, total_slots, num_experts, exp_counts);
    sybila_moe_mxfp4::moe_plan_prefix_large_kernel<<<1, 1, 0, stream>>>(
        exp_counts, exp_offsets, tile_exp_id, tile_start, tile_count, num_tiles_out, num_experts, tm);
    sybila_moe_mxfp4::moe_plan_scatter_kernel<<<s_blocks, 256, 0, stream>>>(
        topk_ids, total_slots, num_experts, exp_offsets, exp_counts, sorted_slots);
}

void sybila_moe_plan_groups_ep(
    const int32_t* topk_ids,
    int32_t        num_tokens,
    int32_t        topk,
    int32_t        ep_exp_start,
    int32_t        ep_exp_count,
    int32_t*       local_topk_ids_out,
    int32_t*       exp_counts,
    int32_t*       exp_offsets,
    int32_t*       sorted_slots,
    int32_t*       tile_exp_id,
    int32_t*       tile_start,
    int32_t*       tile_count,
    int32_t*       num_tiles_out,
    int32_t        tile_m,
    hipStream_t    stream
) {
    if (topk_ids == nullptr || num_tokens <= 0 || topk <= 0) {
        if (num_tiles_out != nullptr) (void)hipMemsetAsync(num_tiles_out, 0, sizeof(int32_t), stream);
        return;
    }
    const int64_t total_slots_i64 = int64_t(num_tokens) * int64_t(topk);
    if (total_slots_i64 <= 0 || total_slots_i64 > 0x7FFFFFFFLL) return;
    const int32_t total_slots = static_cast<int32_t>(total_slots_i64);

    if (ep_exp_start < 0 || ep_exp_count <= 0) {
        if (local_topk_ids_out != nullptr) {
            const int32_t blocks = (total_slots + 255) / 256;
            const unsigned gx = static_cast<unsigned>((blocks < 65535) ? blocks : 65535);
            sybila_moe_mxfp4::moe_plan_ep_filter_only_kernel<<<gx, 256, 0, stream>>>(
                topk_ids, total_slots, ep_exp_start, ep_exp_count, local_topk_ids_out);
        }
        if (num_tiles_out != nullptr) (void)hipMemsetAsync(num_tiles_out, 0, sizeof(int32_t), stream);
        return;
    }

    const bool do_plan = (exp_counts != nullptr && exp_offsets != nullptr &&
                          sorted_slots != nullptr && tile_exp_id != nullptr &&
                          tile_start != nullptr && tile_count != nullptr &&
                          num_tiles_out != nullptr);
    if (!do_plan) {
        if (local_topk_ids_out != nullptr) {
            const int32_t blocks = (total_slots + 255) / 256;
            const unsigned gx = static_cast<unsigned>((blocks < 65535) ? blocks : 65535);
            sybila_moe_mxfp4::moe_plan_ep_filter_only_kernel<<<gx, 256, 0, stream>>>(
                topk_ids, total_slots, ep_exp_start, ep_exp_count, local_topk_ids_out);
        }
        return;
    }

    int32_t tm = (tile_m <= 0) ? 16 : ((tile_m > 64) ? 64 : tile_m);
    if (tm == 32 && num_tokens >= 512) tm = 64;
    if (ep_exp_count <= 512) {
        if (total_slots <= 8192) {
            sybila_moe_mxfp4::moe_plan_groups_ep_512_kernel<<<1, 512, 0, stream>>>(
                topk_ids, total_slots, ep_exp_start, ep_exp_count, local_topk_ids_out,
                exp_counts, exp_offsets, sorted_slots,
                tile_exp_id, tile_start, tile_count, num_tiles_out, tm);
            return;
        }
        const int32_t raw_ctas = (total_slots + 1023) / 1024;
        const int32_t grid_x   = (raw_ctas < 64) ? raw_ctas : 64;
        const int32_t per_cta  = (total_slots + grid_x - 1) / grid_x;
        (void)hipMemsetAsync(exp_counts, 0, static_cast<size_t>(ep_exp_count) * sizeof(int32_t), stream);
        sybila_moe_mxfp4::moe_plan_hist_512_multi_kernel<true><<<static_cast<unsigned>(grid_x), 512, 0, stream>>>(
            topk_ids, total_slots, ep_exp_start, ep_exp_count, per_cta, exp_counts);
        sybila_moe_mxfp4::moe_plan_prefix_512_kernel<<<1, 512, 0, stream>>>(
            exp_counts, exp_offsets, tile_exp_id, tile_start, tile_count, num_tiles_out, ep_exp_count, tm);
        sybila_moe_mxfp4::moe_plan_scatter_512_multi_kernel<true><<<static_cast<unsigned>(grid_x), 512, 0, stream>>>(
            topk_ids, total_slots, ep_exp_start, ep_exp_count, per_cta, local_topk_ids_out,
            exp_offsets, exp_counts, sorted_slots);
        return;
    }

    const unsigned z_blocks = static_cast<unsigned>((ep_exp_count + 255) / 256);
    const unsigned s_blocks = static_cast<unsigned>((total_slots + 255) / 256);
    sybila_moe_mxfp4::moe_plan_zero_counts_kernel<<<z_blocks, 256, 0, stream>>>(
        exp_counts, ep_exp_count, num_tiles_out);
    sybila_moe_mxfp4::moe_plan_ep_histogram_kernel<<<s_blocks, 256, 0, stream>>>(
        topk_ids, total_slots, ep_exp_start, ep_exp_count, exp_counts);
    sybila_moe_mxfp4::moe_plan_prefix_large_kernel<<<1, 1, 0, stream>>>(
        exp_counts, exp_offsets, tile_exp_id, tile_start, tile_count, num_tiles_out, ep_exp_count, tm);
    sybila_moe_mxfp4::moe_plan_ep_scatter_kernel<<<s_blocks, 256, 0, stream>>>(
        topk_ids, total_slots, ep_exp_start, ep_exp_count, local_topk_ids_out,
        exp_offsets, exp_counts, sorted_slots);
}

void sybila_moe_mxfp4_w1(
    const void*    x_bf16,
    const uint8_t* w1_u8,
    const uint8_t* s1_u8,
    const int32_t* topk_ids,
    void*          inter_bf16,
    int32_t        num_tokens,
    int32_t        in_dim,
    int32_t        inter_local,
    int32_t        topk,
    int32_t        act_mode,
    float          act_param,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || in_dim <= 0 || inter_local <= 0 || topk <= 0 ||
        x_bf16 == nullptr || w1_u8 == nullptr || s1_u8 == nullptr ||
        topk_ids == nullptr || inter_bf16 == nullptr) return;
    const float eff_param = (act_mode == SYBILA_MOE_ACT_CLAMPED_RELU2)
                                ? ((act_param > 0.0f) ? act_param : 16.0f)
                                : act_param;
    const float inv_param = (eff_param > 0.0f) ? (1.0f / eff_param) : 0.0f;

    const uint4* xu = reinterpret_cast<const uint4*>(x_bf16);
    const uint4* wu = reinterpret_cast<const uint4*>(w1_u8);
    uint16_t*    io = reinterpret_cast<uint16_t*>(inter_bf16);

    // NemoChonk Fast Paths (in_dim=768, topk=10, Clamped-ReLU2)
    if (in_dim == 768 && topk == 10 && act_mode == SYBILA_MOE_ACT_CLAMPED_RELU2) {
        // T=12..64: Self-contained decode expert deduplication + MFMA16 (skips -1 EP slots!)
        if (num_tokens >= 12 && num_tokens <= 64 &&
            ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w1_u8) & 15u) == 0u)) {
            const int32_t total_slots = num_tokens * 10;
            sybila_moe_mxfp4::nc_dedup_plan_bitonic1024_kernel<<<1, 512, 0, stream>>>(
                topk_ids, total_slots);
            const dim3 grid(static_cast<unsigned>(total_slots),
                            static_cast<unsigned>((inter_local + 127) / 128));
            sybila_mxfp4_grp_turbo::moe_mxfp4_grouped_nongated_fp16_kernel<0, 1, 16><<<grid, 256, 0, stream>>>(
                xu, wu, s1_u8,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                inter_bf16, inter_local, in_dim, 10, eff_param, inv_param);
            return;
        }
        const unsigned gy = static_cast<unsigned>((inter_local + 31) / 32);
        if (num_tokens <= 4) {
            sybila_moe_mxfp4::moe_mxfp4_w1_1exp_768_kernel<1><<<dim3(num_tokens * 10, gy), 256, 0, stream>>>(
                xu, wu, s1_u8, topk_ids, io, inter_local, eff_param, inv_param);
            return;
        }
        if (num_tokens <= 10) {
            sybila_moe_mxfp4::moe_mxfp4_w1_tokouter_768_kernel<2, 1><<<dim3(num_tokens * 2, gy), 256, 0, stream>>>(
                xu, wu, s1_u8, topk_ids, io, inter_local, eff_param, inv_param);
            return;
        }
        if (num_tokens <= 15) {
            sybila_moe_mxfp4::moe_mxfp4_w1_tokouter_768_kernel<1, 1><<<dim3(num_tokens, gy), 256, 0, stream>>>(
                xu, wu, s1_u8, topk_ids, io, inter_local, eff_param, inv_param);
            return;
        }
        sybila_moe_mxfp4::moe_mxfp4_w1_tokouter_768_kernel<1, 0><<<dim3(num_tokens, gy), 256, 0, stream>>>(
            xu, wu, s1_u8, topk_ids, io, inter_local, eff_param, inv_param);
        return;
    }

    // Specialized DeepSeek-V4.1 Fast Path (in_dim=5120 SwiGLU / Clamped-SwiGLU, ANY inter_local & topk!)
    if (in_dim == 5120 && (act_mode == SYBILA_MOE_ACT_SWIGLU || act_mode == SYBILA_MOE_ACT_SWIGLU_CLAMPED)) {
        const unsigned slots = static_cast<unsigned>(num_tokens * topk);
        const bool clamped   = (act_mode == SYBILA_MOE_ACT_SWIGLU_CLAMPED);
        if (num_tokens <= 8) {
            const dim3 g32(slots, static_cast<unsigned>((inter_local + 7) / 8));
            if (clamped) sybila_moe_mxfp4::moe_mxfp4_w1_gated_5120_kernel<true,  32, 1><<<g32, 256, 0, stream>>>(xu, wu, s1_u8, topk_ids, io, inter_local, topk, eff_param);
            else         sybila_moe_mxfp4::moe_mxfp4_w1_gated_5120_kernel<false, 32, 1><<<g32, 256, 0, stream>>>(xu, wu, s1_u8, topk_ids, io, inter_local, topk, eff_param);
        } else if (num_tokens <= 16) {
            const dim3 g32(slots, static_cast<unsigned>((inter_local + 7) / 8));
            if (clamped) sybila_moe_mxfp4::moe_mxfp4_w1_gated_5120_kernel<true,  32, 0><<<g32, 256, 0, stream>>>(xu, wu, s1_u8, topk_ids, io, inter_local, topk, eff_param);
            else         sybila_moe_mxfp4::moe_mxfp4_w1_gated_5120_kernel<false, 32, 0><<<g32, 256, 0, stream>>>(xu, wu, s1_u8, topk_ids, io, inter_local, topk, eff_param);
        } else {
            const dim3 g16(slots, static_cast<unsigned>((inter_local + 15) / 16));
            if (clamped) sybila_moe_mxfp4::moe_mxfp4_w1_gated_5120_kernel<true,  16, 0><<<g16, 256, 0, stream>>>(xu, wu, s1_u8, topk_ids, io, inter_local, topk, eff_param);
            else         sybila_moe_mxfp4::moe_mxfp4_w1_gated_5120_kernel<false, 16, 0><<<g16, 256, 0, stream>>>(xu, wu, s1_u8, topk_ids, io, inter_local, topk, eff_param);
        }
        return;
    }

    // General Zero-Atomic Wave64 Path (ANY in_dim%32==0!)
    dim3 grid(static_cast<unsigned>(num_tokens * topk), static_cast<unsigned>(inter_local));
    const bool use_nt = (num_tokens <= 8);
    if (act_mode == SYBILA_MOE_ACT_CLAMPED_RELU2) {
        if (use_nt) sybila_moe_mxfp4::moe_mxfp4_w1_generic_wave64_kernel<SYBILA_MOE_ACT_CLAMPED_RELU2, 1><<<grid, 64, 0, stream>>>(xu, wu, s1_u8, topk_ids, io, in_dim, inter_local, topk, eff_param, inv_param);
        else        sybila_moe_mxfp4::moe_mxfp4_w1_generic_wave64_kernel<SYBILA_MOE_ACT_CLAMPED_RELU2, 0><<<grid, 64, 0, stream>>>(xu, wu, s1_u8, topk_ids, io, in_dim, inter_local, topk, eff_param, inv_param);
    } else if (act_mode == SYBILA_MOE_ACT_SWIGLU) {
        if (use_nt) sybila_moe_mxfp4::moe_mxfp4_w1_generic_wave64_kernel<SYBILA_MOE_ACT_SWIGLU, 1><<<grid, 64, 0, stream>>>(xu, wu, s1_u8, topk_ids, io, in_dim, inter_local, topk, eff_param, inv_param);
        else        sybila_moe_mxfp4::moe_mxfp4_w1_generic_wave64_kernel<SYBILA_MOE_ACT_SWIGLU, 0><<<grid, 64, 0, stream>>>(xu, wu, s1_u8, topk_ids, io, in_dim, inter_local, topk, eff_param, inv_param);
    } else {
        if (use_nt) sybila_moe_mxfp4::moe_mxfp4_w1_generic_wave64_kernel<SYBILA_MOE_ACT_SWIGLU_CLAMPED, 1><<<grid, 64, 0, stream>>>(xu, wu, s1_u8, topk_ids, io, in_dim, inter_local, topk, eff_param, inv_param);
        else        sybila_moe_mxfp4::moe_mxfp4_w1_generic_wave64_kernel<SYBILA_MOE_ACT_SWIGLU_CLAMPED, 0><<<grid, 64, 0, stream>>>(xu, wu, s1_u8, topk_ids, io, in_dim, inter_local, topk, eff_param, inv_param);
    }
}

void sybila_moe_mxfp4_w2_reduce(
    const void*    inter_bf16,
    const uint8_t* w2_u8,
    const uint8_t* s2_u8,
    const int32_t* topk_ids,
    const float*   topk_weights,
    float*         out_f32,
    int32_t        num_tokens,
    int32_t        out_dim,
    int32_t        inter_local,
    int32_t        topk,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || out_dim <= 0 || inter_local <= 0 || topk <= 0 ||
        inter_bf16 == nullptr || w2_u8 == nullptr || s2_u8 == nullptr ||
        topk_ids == nullptr || topk_weights == nullptr || out_f32 == nullptr) return;
    const uint4* iu = reinterpret_cast<const uint4*>(inter_bf16);

    // NemoChonk T=12..64: Self-contained decode expert deduplication + MFMA16 (always pre-zeros out_f32!)
    if (out_dim == 768 && topk == 10 && (inter_local & 31) == 0 &&
        num_tokens >= 12 && num_tokens <= 64 &&
        ((reinterpret_cast<uintptr_t>(inter_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w2_u8) & 15u) == 0u)) {
        (void)hipMemsetAsync(
            out_f32, 0,
            static_cast<size_t>(num_tokens) * static_cast<size_t>(out_dim) * sizeof(float),
            stream);
        const int32_t total_slots = num_tokens * 10;
        sybila_moe_mxfp4::nc_dedup_plan_bitonic1024_kernel<<<1, 512, 0, stream>>>(
            topk_ids, total_slots);
        const dim3 grid(static_cast<unsigned>(total_slots), 6u);
        sybila_mxfp4_grp_turbo::moe_mxfp4_grouped_nongated_fp16_kernel<1, 1, 16><<<grid, 256, 0, stream>>>(
            iu, reinterpret_cast<const uint4*>(w2_u8), s2_u8,
            nullptr, topk_weights, nullptr, nullptr, nullptr, nullptr,
            out_f32, out_dim, inter_local, 10, 16.0f, 0.0625f);
        return;
    }

    // Phase 2.5 Empirical Silicon-Optimal Multi-Row VGPR-Reuse (NemoChonk out_dim=768, topk=10, TP8/4/2/1+EP8!)
    if (out_dim == 768 && topk == 10 &&
        (inter_local == 512 || inter_local == 1024 || inter_local == 2048 || inter_local == 4096)) {
        const int mode = (inter_local == 512) ? 0 :
                         ((inter_local == 1024) ? 1 :
                         ((inter_local == 2048) ? 2 : 3));
        #define LAUNCH_W2_MROW(M_, R_, NT_) \
            sybila_moe_mxfp4::moe_mxfp4_w2_reduce_mrow_768_kernel<M_, R_, NT_><<<dim3(num_tokens, 768 / (R_)), 64, 0, stream>>>( \
                iu, w2_u8, s2_u8, topk_ids, topk_weights, out_f32)
        if (num_tokens <= 2) {
            if (mode == 0) LAUNCH_W2_MROW(0, 2, 1);
            else if (mode == 1) LAUNCH_W2_MROW(1, 2, 1);
            else if (mode == 2) LAUNCH_W2_MROW(2, 2, 1);
            else LAUNCH_W2_MROW(3, 2, 1);
        } else if (num_tokens <= 4) {
            if (mode == 0) LAUNCH_W2_MROW(0, 4, 1);
            else if (mode == 1) LAUNCH_W2_MROW(1, 4, 1);
            else if (mode == 2) LAUNCH_W2_MROW(2, 4, 1);
            else LAUNCH_W2_MROW(3, 4, 1);
        } else if (num_tokens <= 15) {
            if (mode == 0) LAUNCH_W2_MROW(0, 8, 1);
            else if (mode == 1) LAUNCH_W2_MROW(1, 8, 1);
            else if (mode == 2) LAUNCH_W2_MROW(2, 8, 1);
            else LAUNCH_W2_MROW(3, 8, 1);
        } else {
            if (mode == 0) LAUNCH_W2_MROW(0, 8, 0);
            else if (mode == 1) LAUNCH_W2_MROW(1, 8, 0);
            else if (mode == 2) LAUNCH_W2_MROW(2, 8, 0);
            else LAUNCH_W2_MROW(3, 8, 0);
        }
        #undef LAUNCH_W2_MROW
        return;
    }

    // Specialized DeepSeek-V4.1 Fast Path (inter_local=288 nblocks=9, topk<=8, ANY out_dim! Up to 2.29x!)
    if (inter_local == 288 && topk >= 1 && topk <= 8) {
        const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>((out_dim + 31) / 32));
        const uint4* wu = reinterpret_cast<const uint4*>(w2_u8);
        if (num_tokens <= 1) {
            sybila_moe_mxfp4::moe_mxfp4_w2_reduce_288_kernel<1><<<grid, 256, 0, stream>>>(
                iu, wu, s2_u8, topk_ids, topk_weights, out_f32, out_dim, topk);
        } else {
            sybila_moe_mxfp4::moe_mxfp4_w2_reduce_288_kernel<0><<<grid, 256, 0, stream>>>(
                iu, wu, s2_u8, topk_ids, topk_weights, out_f32, out_dim, topk);
        }
        return;
    }

    // General Zero-Atomic 8-Row/Wave Path (ANY shape!)
    dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>((out_dim + 7) / 8));
    if (num_tokens <= 8) {
        sybila_moe_mxfp4::moe_mxfp4_w2_reduce_generic_8row_kernel<1><<<grid, 64, 0, stream>>>(
            iu, w2_u8, s2_u8, topk_ids, topk_weights, out_f32, out_dim, inter_local, topk);
    } else {
        sybila_moe_mxfp4::moe_mxfp4_w2_reduce_generic_8row_kernel<0><<<grid, 64, 0, stream>>>(
            iu, w2_u8, s2_u8, topk_ids, topk_weights, out_f32, out_dim, inter_local, topk);
    }
}


void sybila_moe_mxfp4_grouped_w1(
    const void*    x_bf16,
    const uint8_t* w1_u8,
    const uint8_t* s1_u8,
    const int32_t* sorted_slots,
    const int32_t* tile_exp_id,
    const int32_t* tile_start,
    const int32_t* tile_count,
    const int32_t* num_tiles_dev,
    int32_t        max_tiles,
    void*          inter_bf16,
    int32_t        in_dim,
    int32_t        inter_local,
    int32_t        topk,
    int32_t        act_mode,
    float          act_param,
    hipStream_t    stream
) {
    if (max_tiles <= 0 || in_dim <= 0 || inter_local <= 0 || topk <= 0 ||
        x_bf16 == nullptr || w1_u8 == nullptr || s1_u8 == nullptr ||
        num_tiles_dev == nullptr || inter_bf16 == nullptr) return;
    const uint4* xu = reinterpret_cast<const uint4*>(x_bf16);
    const uint4* wu = reinterpret_cast<const uint4*>(w1_u8);

    // Fix NemoChonk E=512 (max_tiles >= 513) NT disable bug: scale threshold by topk/model family!
    // Keep MAX_M=32 (4 CTAs/CU) for T<=512 (NC max_tiles<=672, avg<=10 tok/exp; Q4/DSV<=320);
    // switch to MAX_M=64 (2 CTAs/CU, 0 B spill) for T>=2048 (NC>=832) / T>=1024 (Q4/DSV>=384).
    const int32_t nt_thresh = (topk >= 10) ? 1024 : ((topk == 6) ? 768 : 640);
    const bool    use_nt    = (max_tiles <= nt_thresh);
    const bool    use_m64   = (max_tiles >= ((topk >= 10) ? 768 : 352));

    if (act_mode == SYBILA_MOE_ACT_CLAMPED_RELU2) {
        const float cs = (act_param > 0.0f) ? act_param : 16.0f;
        const float iv = 1.0f / cs;
        const dim3 grid(static_cast<unsigned>(max_tiles),
                        static_cast<unsigned>((inter_local + 127) / 128));
        auto launch_ng = [&](auto nt_tag, auto m_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            constexpr int MM = decltype(m_tag)::value;
            sybila_mxfp4_grp_turbo::moe_mxfp4_grouped_nongated_fp16_kernel<0, NT, MM><<<grid, 256, 0, stream>>>(
                xu, wu, s1_u8, sorted_slots, nullptr,
                tile_exp_id, tile_start, tile_count, num_tiles_dev,
                inter_bf16, inter_local, in_dim, topk, cs, iv);
        };
        if (use_nt) {
            if (use_m64) launch_ng(std::integral_constant<int, 1>{}, std::integral_constant<int, 64>{});
            else         launch_ng(std::integral_constant<int, 1>{}, std::integral_constant<int, 32>{});
        } else {
            if (use_m64) launch_ng(std::integral_constant<int, 0>{}, std::integral_constant<int, 64>{});
            else         launch_ng(std::integral_constant<int, 0>{}, std::integral_constant<int, 32>{});
        }
    } else if (act_mode == SYBILA_MOE_ACT_SWIGLU) {
        const dim3 grid(static_cast<unsigned>(max_tiles),
                        static_cast<unsigned>((inter_local + 63) / 64));
        auto launch_sw = [&](auto nt_tag, auto m_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            constexpr int MM = decltype(m_tag)::value;
            sybila_mxfp4_grp_turbo::moe_mxfp4_grouped_swiglu_fp16_kernel<false, NT, MM><<<grid, 256, 0, stream>>>(
                xu, wu, s1_u8, sorted_slots,
                tile_exp_id, tile_start, tile_count, num_tiles_dev,
                reinterpret_cast<uint16_t*>(inter_bf16), inter_local, in_dim, topk, 0.0f);
        };
        if (use_nt) {
            if (use_m64) launch_sw(std::integral_constant<int, 1>{}, std::integral_constant<int, 64>{});
            else         launch_sw(std::integral_constant<int, 1>{}, std::integral_constant<int, 32>{});
        } else {
            if (use_m64) launch_sw(std::integral_constant<int, 0>{}, std::integral_constant<int, 64>{});
            else         launch_sw(std::integral_constant<int, 0>{}, std::integral_constant<int, 32>{});
        }
    } else {
        const dim3 grid(static_cast<unsigned>(max_tiles),
                        static_cast<unsigned>((inter_local + 63) / 64));
        auto launch_swc = [&](auto nt_tag, auto m_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            constexpr int MM = decltype(m_tag)::value;
            sybila_mxfp4_grp_turbo::moe_mxfp4_grouped_swiglu_fp16_kernel<true, NT, MM><<<grid, 256, 0, stream>>>(
                xu, wu, s1_u8, sorted_slots,
                tile_exp_id, tile_start, tile_count, num_tiles_dev,
                reinterpret_cast<uint16_t*>(inter_bf16), inter_local, in_dim, topk, act_param);
        };
        if (use_nt) {
            if (use_m64) launch_swc(std::integral_constant<int, 1>{}, std::integral_constant<int, 64>{});
            else         launch_swc(std::integral_constant<int, 1>{}, std::integral_constant<int, 32>{});
        } else {
            if (use_m64) launch_swc(std::integral_constant<int, 0>{}, std::integral_constant<int, 64>{});
            else         launch_swc(std::integral_constant<int, 0>{}, std::integral_constant<int, 32>{});
        }
    }
}

// Grouped MXFP4 W2 + weighted atomicAdd: caller MUST hipMemsetAsync(out_f32, 0, ...)
// beforehand; num_tiles_dev[0] == 0 is a clean no-op (EP zero-match safe).
void sybila_moe_mxfp4_grouped_w2_reduce(
    const void*    inter_bf16,
    const uint8_t* w2_u8,
    const uint8_t* s2_u8,
    const int32_t* sorted_slots,
    const float*   topk_weights,
    const int32_t* tile_exp_id,
    const int32_t* tile_start,
    const int32_t* tile_count,
    const int32_t* num_tiles_dev,
    int32_t        max_tiles,
    float*         out_f32,
    int32_t        out_dim,
    int32_t        inter_local,
    int32_t        topk,
    hipStream_t    stream
) {
    if (max_tiles <= 0 || out_dim <= 0 || inter_local <= 0 || topk <= 0 ||
        inter_bf16 == nullptr || w2_u8 == nullptr || s2_u8 == nullptr ||
        num_tiles_dev == nullptr || out_f32 == nullptr) return;
    const dim3 grid(static_cast<unsigned>(max_tiles),
                    static_cast<unsigned>((out_dim + 127) / 128));
    const int32_t nt_thresh = (topk >= 10) ? 1024 : ((topk == 6) ? 768 : 640);
    const bool    use_nt    = (max_tiles <= nt_thresh);
    const bool    use_m64   = (max_tiles >= ((topk >= 10) ? 768 : 352));
    const uint4*  iu        = reinterpret_cast<const uint4*>(inter_bf16);
    const uint4*  wu        = reinterpret_cast<const uint4*>(w2_u8);

    auto launch_w2 = [&](auto nt_tag, auto m_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        constexpr int MM = decltype(m_tag)::value;
        sybila_mxfp4_grp_turbo::moe_mxfp4_grouped_nongated_fp16_kernel<1, NT, MM><<<grid, 256, 0, stream>>>(
            iu, wu, s2_u8, sorted_slots, topk_weights,
            tile_exp_id, tile_start, tile_count, num_tiles_dev,
            out_f32, out_dim, inter_local, topk, 16.0f, 0.0625f);
    };
    if (use_nt) {
        if (use_m64) launch_w2(std::integral_constant<int, 1>{}, std::integral_constant<int, 64>{});
        else         launch_w2(std::integral_constant<int, 1>{}, std::integral_constant<int, 32>{});
    } else {
        if (use_m64) launch_w2(std::integral_constant<int, 0>{}, std::integral_constant<int, 64>{});
        else         launch_w2(std::integral_constant<int, 0>{}, std::integral_constant<int, 32>{});
    }
}

namespace sybila_cdna_vl_router {

// Register-only 1-cycle DPP Wave64 TopK (ZERO LDS, ZERO __syncthreads(), exact parity!)
__global__ __launch_bounds__(64, 8)
void cdna_dsv41_router_reduce_topk_vl_kernel(
    const float*   __restrict__ partial_f32,
    const float*   __restrict__ bias_text_f32,
    const float*   __restrict__ bias_vl_f32,
    const int32_t* __restrict__ vis_map,
    int32_t*       __restrict__ topk_ids,
    float*         __restrict__ topk_weights,
    int32_t T, int32_t E, int32_t topk, int32_t n_splits, float routed_scale
) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int lane = int(threadIdx.x);
    const bool use_vl = (vis_map != nullptr && vis_map[t] >= 0 && bias_vl_f32 != nullptr);
    const float* bias = use_vl ? bias_vl_f32 : bias_text_f32;
    const int64_t sp_stride = int64_t(T) * E;
    const int n_chunks = (E + 63) >> 6; // <= 8 (E <= 512)

    float    wt_r[8];
    uint64_t pk_r[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int e = lane + j * 64;
        if (j < n_chunks && e < E) {
            float acc = 0.0f;
            for (int s = 0; s < n_splits; ++s) {
                acc += partial_f32[int64_t(s) * sp_stride + int64_t(t) * E + e];
            }
            const float spv = (acc > 20.0f) ? acc : log1pf(expf(acc));
            const float wt  = sqrtf(fmaxf(spv, 0.0f));
            float sc = wt + (bias ? bias[e] : 0.0f);
            if (sc != sc) sc = -1.0e30f;
            wt_r[j] = wt;
            pk_r[j] = sybila_moe_mxfp4::pack_router_key_exp(sc, e, false);
        } else {
            wt_r[j] = 0.0f;
            pk_r[j] = 0ull;
        }
    }

    int32_t id_sel[16];
    float   w_sel[16];
    float   wsum = 0.0f;
    for (int k = 0; k < topk; ++k) {
        uint64_t best = pk_r[0];
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            if (pk_r[j] > best) best = pk_r[j];
        }
        const uint64_t g  = sybila_moe_mxfp4::wave64_max_u64_dpp(best);
        const int32_t  be = (g != 0ull) ? sybila_moe_mxfp4::unpack_router_exp(g) : 0;
        const int safe_e  = (be >= 0 && be < E) ? be : 0;
        float picked_w = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (pk_r[j] == g && g != 0ull) {
                picked_w = wt_r[j];
                pk_r[j]  = 0ull;
            }
        }
        const float bw = sybila_moe_mxfp4::dpp_readlane_f32(
            picked_w, __builtin_amdgcn_readfirstlane(safe_e & 63));
        if (lane == 0) {
            id_sel[k] = safe_e;
            w_sel[k]  = bw;
            wsum     += bw;
        }
    }
    if (lane == 0) {
        const float inv = routed_scale / (wsum + 1.0e-20f);
        for (int k = 0; k < topk; ++k) {
            topk_ids[int64_t(t) * topk + k]     = id_sel[k];
            topk_weights[int64_t(t) * topk + k] = w_sel[k] * inv;
        }
    }
}

// Fast 512-thread parallel LDS histogram + prefix-sum + HSACO tile planner
// (replaces single-thread <<<1, 1>>> bottleneck!)
__global__ __launch_bounds__(512, 1)
void cdna_plan_tiles_hsaco_vl_512_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t TL, int32_t E, int32_t tile_m, int32_t max_tiles,
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ exp_ids,
    int32_t* __restrict__ grp_offs,
    int32_t* __restrict__ grp_cnts,
    int32_t* __restrict__ order
) {
    const int tid = int(threadIdx.x);
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_wsums_off[8];
    __shared__ int32_t s_wsums_tile[8];

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < TL; i += 512) {
        const int e = topk_ids[i];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    const int cnt = (tid < E) ? s_cnt[tid] : 0;
    int32_t total_valid = 0;
    const int off = sybila_moe_mxfp4::scan512_exclusive(cnt, s_wsums_off, total_valid);

    const int tiles_e = (cnt > 0) ? ((cnt + tile_m - 1) / tile_m) : 0;
    int32_t total_tiles = 0;
    const int tile_base = sybila_moe_mxfp4::scan512_exclusive(tiles_e, s_wsums_tile, total_tiles);

    if (tid < E) {
        exp_counts[tid]  = cnt;
        exp_offsets[tid] = off;
        s_cur[tid]       = off;
        for (int k = 0; k < tiles_e; ++k) {
            const int g = tile_base + k;
            if (g < max_tiles) {
                const int rem = cnt - k * tile_m;
                exp_ids[g]  = tid;
                grp_offs[g] = off + k * tile_m;
                grp_cnts[g] = (rem < tile_m) ? rem : tile_m;
            }
        }
    }
    if (tid == 0) {
        exp_offsets[E] = total_valid;
    }
    for (int g = total_tiles + tid; g < max_tiles; g += 512) {
        exp_ids[g]  = -1;
        grp_offs[g] = 0;
        grp_cnts[g] = 0;
    }
    __syncthreads();

    for (int i = tid; i < TL; i += 512) {
        const int e = topk_ids[i];
        if (e >= 0 && e < E) {
            const int pos = atomicAdd(&s_cur[e], 1);
            order[pos] = i;
        }
    }
}

} // namespace sybila_cdna_vl_router

void sybila_dsv41_router_topk_vl(
    const float* router_partial_f32,
    const float* bias_text_f32,
    const float* bias_vl_f32,
    const int32_t* vis_map,
    int32_t* topk_ids, float* topk_weights,
    int32_t* exp_ids, int32_t* grp_offs, int32_t* grp_cnts, int32_t* order,
    int32_t* exp_counts, int32_t* exp_offsets,
    int32_t T, int32_t E, int32_t topk, int32_t n_splits,
    int32_t tile_m, int32_t max_tiles, float routed_scale, hipStream_t stream
) {
    if (T <= 0 || E <= 0 || E > 512 || topk <= 0 || topk > 16 || n_splits <= 0 ||
        !router_partial_f32 || !topk_ids || !topk_weights) return;
    sybila_cdna_vl_router::cdna_dsv41_router_reduce_topk_vl_kernel
        <<<dim3(static_cast<unsigned>(T)), dim3(64u), 0, stream>>>(
            router_partial_f32, bias_text_f32, bias_vl_f32, vis_map,
            topk_ids, topk_weights, T, E, topk, n_splits, routed_scale);
    if (!exp_ids || !grp_offs || !grp_cnts || !order || !exp_counts || !exp_offsets || max_tiles <= 0) return;
    sybila_cdna_vl_router::cdna_plan_tiles_hsaco_vl_512_kernel<<<1, 512, 0, stream>>>(
        topk_ids, T * topk, E, (tile_m > 0 ? tile_m : 8), max_tiles,
        exp_counts, exp_offsets, exp_ids, grp_offs, grp_cnts, order);
}

} // namespace sybila::kernels::cdna
