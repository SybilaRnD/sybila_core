// ============================================================================
// sybila_moe_fp8_turbo.hip вЂ” Branchless FTZ=0 FP8-Block128 MoE for sybila_core
// Target: AMD Instinct MI250 (gfx90a / CDNA2), Wave64, -O3 -fno-fast-math
//
// Exact C ABI matching include/sybila/ops.h:
//   - sybila_moe_fp8_g1_swiglu
//   - sybila_moe_fp8_g2_reduce
//   - sybila_moe_fp8_grouped_g1_swiglu
//   - sybila_moe_fp8_grouped_g2_reduce
//
// Key Hardware Optimizations vs legacy qwen4_moe_fp8.hip:
//   1. ZERO s_fp8_lut[256] LDS LUT (eliminates random LDS bank conflicts & 512B init):
//      Branchless 9-VALU/4-byte OCP FP8 E4M3FN -> NORMAL FP16 (even={b0,b2}, odd={b1,b3})
//      via v_pk_mul_f16(..., 256.0). Requires IEEE FP16 denormal preserve (FTZ=0, default
//      under -fno-fast-math on gfx90a). Promotes ALL 14 E4M3FN subnormals (+-1..+-7) to
//      normal FP16 (>= 2^-9), guaranteeing 254/254 finite-exact results in gfx90a
//      v_dot2_f32_f16 and v_mfma_f32_16x16x16f16 (which flush FP16 denormal inputs!).
//   2. True single-instruction 128B-coalesced global_load_dwordx4/x2 via u32x4_t / u32x2_t
//      (fixes scalar-split __builtin_nontemporal_load on uint4 members).
//   3. Decode G1: Zero-LDS SlotOuter-1R + v_dot2_f32_f16 + 1-cycle DPP + v_exp_f32 SiLU,
//      switching NT=1 (T<=4) -> CA (T>=5) for L2 reuse on hot experts.
//   4. Decode G2: Parallel-Expert 4-Wave 2-Row (T<=4, topk=8, all 8 experts in flight,
//      0 atomicAdd, 100% bit-deterministic) + Zero-LDS Multi-Row mR2/mR4 CA (T>=5).
//   5. Prefill Grouped G1: Exact 16,384 B XOR-swizzled bank-free LDS (raw FP8 s_w -> HALF
//      the LDS -> 122 VGPR, 0 spills, 4 CTAs/CU) + software-pipelined Gate->Up->NextK
//      prefetch + inline FP8 unpack hidden inside 16/32-cycle v_mfma_f32_16x16x16f16.
//   6. Prefill Grouped G2: Bank-free padded STR=132/W_STR=34 raw-FP8 LDS + LDS s_slots/
//      s_weights (0 epilogue global loads) + N=128 (2x fewer CTAs/barriers) & N=64 adaptive
//      dispatch via host max_tiles + hardware global_atomic_add_f32 (unsafeAtomicAdd).
//
// ALL kernels compile with 0 warnings (-Wall -Wextra) and 0 VGPR spills (ScratchSize=0).
// ============================================================================

#include "sybila/ops.h"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

namespace sybila_moe_fp8_k {

using Fp16x2  = __fp16   __attribute__((ext_vector_type(2)));
using Fp16x4  = __fp16   __attribute__((ext_vector_type(4)));
using Float4  = float    __attribute__((ext_vector_type(4)));
using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using u32x2_t = uint32_t __attribute__((ext_vector_type(2)));

template <int NT_LOAD>
__device__ __forceinline__ uint4 load_u4(const uint4* p) {
    if constexpr (NT_LOAD) {
        u32x4_t v = __builtin_nontemporal_load(reinterpret_cast<const u32x4_t*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    } else {
        return *p;
    }
}

template <int NT_LOAD>
__device__ __forceinline__ uint2 load_u2(const uint2* p) {
    if constexpr (NT_LOAD) {
        u32x2_t v = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(p));
        return make_uint2(v[0], v[1]);
    } else {
        return *p;
    }
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
}

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t packed) {
    return __builtin_bit_cast(float, (packed & 0xFFFFu) << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t packed) {
    return __builtin_bit_cast(float, packed & 0xFFFF0000u);
}

// Exact IEEE-754 RNE FP32 -> BF16 (preserves NaN as qNaN).
__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float silu_fast_f32(float x) {
    return x / (1.0f + __builtin_amdgcn_exp2f(-x * 1.44269504088896340736f));
}

// Exact BF16 -> FP16x2 conversion in even/odd order ({x0,x2}, {x1,x3}) via 2x v_cvt_pkrtz_f16_f32.
// Bit-exact for ALL normal BF16 in [6.1e-5, 65504] and saturates |x| > 65504 to finite +-65504.
__device__ __forceinline__ void bf16x4_to_fp16x2_evenodd(
    uint32_t p0, uint32_t p1, Fp16x2& even_out, Fp16x2& odd_out
) {
    even_out = __builtin_amdgcn_cvt_pkrtz(bf16_lo_to_f32(p0), bf16_lo_to_f32(p1));
    odd_out  = __builtin_amdgcn_cvt_pkrtz(bf16_hi_to_f32(p0), bf16_hi_to_f32(p1));
}

// Branchless 254/254 finite-exact OCP FP8 E4M3FN -> NORMAL FP16 (even={b0,b2}, odd={b1,b3}).
// Requires FTZ=0 (gfx90a default under -fno-fast-math).
__device__ __forceinline__ void unpack4_fp8_exact_evenodd(
    uint32_t w, Fp16x2& even_out, Fp16x2& odd_out
) {
    const Fp16x2 k256 = {(__fp16)256.0f, (__fp16)256.0f};
    const uint32_t e = ((w & 0x00800080u) << 8) | ((w & 0x007F007Fu) << 7);
    const uint32_t o =  (w & 0x80008000u)       | ((w >> 1) & 0x3F803F80u);
    even_out = __builtin_bit_cast(Fp16x2, e) * k256;
    odd_out  = __builtin_bit_cast(Fp16x2, o) * k256;
}

__device__ __forceinline__ Fp16x4 unpack4_fp8_exact_fp16x4(uint32_t w) {
    Fp16x2 ev, od;
    unpack4_fp8_exact_evenodd(w, ev, od);
    return __builtin_bit_cast(
        Fp16x4, make_uint2(__builtin_bit_cast(uint32_t, ev), __builtin_bit_cast(uint32_t, od)));
}

__device__ __forceinline__ float fp8_e4m3fn_scalar_to_f32(uint8_t b) {
    const uint32_t sign = (uint32_t(b) & 0x80u) << 8;
    const uint32_t em   = (uint32_t(b) & 0x7Fu) << 7;
    const uint16_t raw  = uint16_t(sign | em);
    return float(__builtin_bit_cast(__fp16, raw) * (__fp16)256.0f);
}

__device__ __forceinline__ void load_x16_to_fp16(const uint4& xa, const uint4& xb, Fp16x2 x[8]) {
    bf16x4_to_fp16x2_evenodd(xa.x, xa.y, x[0], x[1]);
    bf16x4_to_fp16x2_evenodd(xa.z, xa.w, x[2], x[3]);
    bf16x4_to_fp16x2_evenodd(xb.x, xb.y, x[4], x[5]);
    bf16x4_to_fp16x2_evenodd(xb.z, xb.w, x[6], x[7]);
}

__device__ __forceinline__ float dot16_fp16_fp8(const Fp16x2 x[8], const uint4& w) {
    float acc = 0.0f;
    Fp16x2 ev, od;
    unpack4_fp8_exact_evenodd(w.x, ev, od);
    acc = __builtin_amdgcn_fdot2(x[0], ev, acc, false);
    acc = __builtin_amdgcn_fdot2(x[1], od, acc, false);
    unpack4_fp8_exact_evenodd(w.y, ev, od);
    acc = __builtin_amdgcn_fdot2(x[2], ev, acc, false);
    acc = __builtin_amdgcn_fdot2(x[3], od, acc, false);
    unpack4_fp8_exact_evenodd(w.z, ev, od);
    acc = __builtin_amdgcn_fdot2(x[4], ev, acc, false);
    acc = __builtin_amdgcn_fdot2(x[5], od, acc, false);
    unpack4_fp8_exact_evenodd(w.w, ev, od);
    acc = __builtin_amdgcn_fdot2(x[6], ev, acc, false);
    acc = __builtin_amdgcn_fdot2(x[7], od, acc, false);
    return acc;
}

__device__ __forceinline__ float dot8_fp16_fp8(const Fp16x2 x[4], const uint2& w) {
    float acc = 0.0f;
    Fp16x2 ev, od;
    unpack4_fp8_exact_evenodd(w.x, ev, od);
    acc = __builtin_amdgcn_fdot2(x[0], ev, acc, false);
    acc = __builtin_amdgcn_fdot2(x[1], od, acc, false);
    unpack4_fp8_exact_evenodd(w.y, ev, od);
    acc = __builtin_amdgcn_fdot2(x[2], ev, acc, false);
    acc = __builtin_amdgcn_fdot2(x[3], od, acc, false);
    return acc;
}

template <int CTRL>
__device__ __forceinline__ float dpp_add(float v) {
    int i = __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), CTRL, 0xF, 0xF, false);
    return v + __builtin_bit_cast(float, i);
}

template <int K_LANES>
__device__ __forceinline__ float subwave_sum_dpp(float v) {
    v = dpp_add<0xB1>(v);
    v = dpp_add<0x4E>(v);
    if constexpr (K_LANES >= 8)  v = dpp_add<0x104>(v);
    if constexpr (K_LANES >= 16) v = dpp_add<0x108>(v);
    if constexpr (K_LANES >= 32) v += __shfl_down(v, 16, 64);
    if constexpr (K_LANES >= 64) v += __shfl_down(v, 32, 64);
    return v;
}

// ============================================================================
// 1. Decode G1 + SwiGLU: Zero-LDS Branchless SlotOuter-1R
//    - Fast zero-loop specialization for hidden_size == 2048 (Qwen4)
//    - General K%128==0 fast path for any hidden_size (e.g. 7168 DSV4.1)
// ============================================================================
template <int NT_LOAD>
__global__ __launch_bounds__(64, 8)
void moe_fp8_g1_swiglu_h2048_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ w13_fp8,
    const float*    __restrict__ s13_f32,
    const int32_t*  __restrict__ topk_ids,
    uint16_t*       __restrict__ inter_bf16,
    int32_t                      inter_local,
    int32_t                      n_sc_l,
    int32_t                      topk
) {
    const int slot = blockIdx.x;
    const int n    = blockIdx.y;
    const int tok  = (topk == 8) ? (slot >> 3) : (slot / topk);
    const int e    = topk_ids[slot];
    if (e < 0) return;

    const int lane   = threadIdx.x;
    const int k_blk0 = lane >> 3;
    const int k_blk1 = k_blk0 + 8;
    const int n_blk  = (n_sc_l > 1) ? (n >> 7) : 0;

    const uint8_t* exp_w13 = w13_fp8 + int64_t(e) * (2 * inter_local) * 2048;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(exp_w13 + int64_t(n) * 2048);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(exp_w13 + int64_t(inter_local + n) * 2048);

    const uint4 wg0 = load_u4<NT_LOAD>(wg_u4 + lane);
    const uint4 wu0 = load_u4<NT_LOAD>(wu_u4 + lane);
    const uint4 wg1 = load_u4<NT_LOAD>(wg_u4 + lane + 64);
    const uint4 wu1 = load_u4<NT_LOAD>(wu_u4 + lane + 64);

    const uint4* x_row_u4 = reinterpret_cast<const uint4*>(x_bf16 + int64_t(tok) * 2048);
    const float* sg_ptr   = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_blk) * 16;
    const float* su_ptr   = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_sc_l + n_blk) * 16;

    Fp16x2 x0[8];
    load_x16_to_fp16(x_row_u4[lane * 2 + 0], x_row_u4[lane * 2 + 1], x0);
    float g_tot = dot16_fp16_fp8(x0, wg0) * sg_ptr[k_blk0];
    float u_tot = dot16_fp16_fp8(x0, wu0) * su_ptr[k_blk0];

    Fp16x2 x1[8];
    load_x16_to_fp16(x_row_u4[(lane + 64) * 2 + 0], x_row_u4[(lane + 64) * 2 + 1], x1);
    g_tot = fmaf(dot16_fp16_fp8(x1, wg1), sg_ptr[k_blk1], g_tot);
    u_tot = fmaf(dot16_fp16_fp8(x1, wu1), su_ptr[k_blk1], u_tot);

    g_tot = subwave_sum_dpp<64>(g_tot);
    u_tot = subwave_sum_dpp<64>(u_tot);

    if (lane == 0) {
        inter_bf16[int64_t(slot) * inter_local + n] = f32_to_bf16_rne(silu_fast_f32(g_tot) * u_tot);
    }
}

template <int NT_LOAD>
__global__ __launch_bounds__(64, 8)
void moe_fp8_g1_swiglu_k128_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ w13_fp8,
    const float*    __restrict__ s13_f32,
    const int32_t*  __restrict__ topk_ids,
    uint16_t*       __restrict__ inter_bf16,
    int32_t                      hidden_size,
    int32_t                      inter_local,
    int32_t                      n_sc_l,
    int32_t                      topk
) {
    const int slot = blockIdx.x;
    const int n    = blockIdx.y;
    const int tok  = (topk == 8) ? (slot >> 3) : (slot / topk);
    const int e    = topk_ids[slot];
    if (e < 0) return;

    const int lane       = threadIdx.x;
    const int kb_sub     = lane >> 3; // 0..7 (8 lanes * 16B = 128B = 1 scale block)
    const int num_k_blks = hidden_size >> 7;
    const int n_blk      = (n_sc_l > 1) ? (n >> 7) : 0;

    const uint8_t* exp_w13 = w13_fp8 + int64_t(e) * (2 * inter_local) * hidden_size;
    const uint4* wg_u4     = reinterpret_cast<const uint4*>(exp_w13 + int64_t(n) * hidden_size);
    const uint4* wu_u4     = reinterpret_cast<const uint4*>(exp_w13 + int64_t(inter_local + n) * hidden_size);
    const uint4* x_row_u4  = reinterpret_cast<const uint4*>(x_bf16 + int64_t(tok) * hidden_size);
    const float* sg_ptr    = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_blk) * num_k_blks;
    const float* su_ptr    = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_sc_l + n_blk) * num_k_blks;

    float g_tot = 0.0f;
    float u_tot = 0.0f;
    const int h_u4 = hidden_size >> 4;

    for (int k_u4 = lane; k_u4 < h_u4; k_u4 += 64) {
        const int kb = (k_u4 >> 3);
        const uint4 wg = load_u4<NT_LOAD>(wg_u4 + k_u4);
        const uint4 wu = load_u4<NT_LOAD>(wu_u4 + k_u4);
        Fp16x2 xf[8];
        load_x16_to_fp16(x_row_u4[k_u4 * 2 + 0], x_row_u4[k_u4 * 2 + 1], xf);
        g_tot = fmaf(dot16_fp16_fp8(xf, wg), sg_ptr[kb], g_tot);
        u_tot = fmaf(dot16_fp16_fp8(xf, wu), su_ptr[kb], u_tot);
    }
    (void)kb_sub;

    g_tot = subwave_sum_dpp<64>(g_tot);
    u_tot = subwave_sum_dpp<64>(u_tot);

    if (lane == 0) {
        inter_bf16[int64_t(slot) * inter_local + n] = f32_to_bf16_rne(silu_fast_f32(g_tot) * u_tot);
    }
}

// ============================================================================
// 2. Decode G2 + Top-K Reduce (ZERO atomicAdd, 100% bit-deterministic)
//    - Path A (T <= 4, topk == 8): 4-Wave Parallel-Expert 2-Row (all 8 experts in flight!)
//    - Path B (T >= 5): Zero-LDS Multi-Row VGPR-inter-reuse (2R/4R, CA L2 reuse)
//    - Path C: Generic fallback for arbitrary inter_local / hidden_size / topk
// ============================================================================
template <int INTER_LOCAL, int ROWS_PER_GROUP, int NT_LOAD>
__global__ __launch_bounds__(256, 4)
void moe_fp8_g2_reduce_parexp4w_topk8_kernel(
    const uint16_t* __restrict__ inter_bf16,
    const uint8_t*  __restrict__ w2_fp8,
    const float*    __restrict__ s2_f32,
    const int32_t*  __restrict__ topk_ids,
    const float*    __restrict__ topk_weights,
    float*          __restrict__ out_f32,
    int32_t                      hidden_size,
    int32_t                      n_sc_l
) {
    constexpr int K_LANES = (INTER_LOCAL == 64)  ? 8 :
                            (INTER_LOCAL == 128) ? 8 :
                            (INTER_LOCAL == 256) ? 16 : 32;
    constexpr int GROUPS_PER_WAVE = 64 / K_LANES;
    constexpr int COLS_PER_CTA    = GROUPS_PER_WAVE * ROWS_PER_GROUP;

    const int tok   = blockIdx.x;
    const int tid   = threadIdx.x;
    const int wave  = tid >> 6; // 0..3 -> 2 experts/wave
    const int lane  = tid & 63;
    const int grp   = lane / K_LANES;
    const int k_sub = lane & (K_LANES - 1);
    const int n_cta = blockIdx.y * COLS_PER_CTA;
    const int n0    = n_cta + grp * ROWS_PER_GROUP;
    const int n_blk = n_cta >> 7;
    const int h_sc  = hidden_size >> 7;
    const int kb    = (INTER_LOCAL == 64) ? 0 : (k_sub >> 3);

    const int32_t* tok_ids = topk_ids + int64_t(tok) * 8;
    const float*   tok_w   = topk_weights + int64_t(tok) * 8;
    const int ks0 = wave * 2;

    int e_arr[2];
    [[maybe_unused]] uint2 w2_arr[2][ROWS_PER_GROUP];
    [[maybe_unused]] uint4 w4_arr[2][ROWS_PER_GROUP];

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int e = tok_ids[ks0 + p];
        e_arr[p] = e;
        if (e >= 0) {
            const uint8_t* ew = w2_fp8 + (int64_t(e) * hidden_size + n0) * INTER_LOCAL;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                if constexpr (INTER_LOCAL == 64) {
                    w2_arr[p][r] = load_u2<NT_LOAD>(reinterpret_cast<const uint2*>(ew + int64_t(r) * 64) + k_sub);
                } else {
                    w4_arr[p][r] = load_u4<NT_LOAD>(reinterpret_cast<const uint4*>(ew + int64_t(r) * INTER_LOCAL) + k_sub);
                }
            }
        }
    }

    float acc[ROWS_PER_GROUP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_GROUP; ++r) acc[r] = 0.0f;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int e = e_arr[p];
        if (e >= 0) {
            const int ks = ks0 + p;
            const float sc = s2_f32[(int64_t(e) * h_sc + n_blk) * n_sc_l + kb] * tok_w[ks];
            if constexpr (INTER_LOCAL == 64) {
                const uint4 xv = reinterpret_cast<const uint4*>(
                    inter_bf16 + (int64_t(tok) * 8 + ks) * 64)[k_sub];
                Fp16x2 xf[4];
                bf16x4_to_fp16x2_evenodd(xv.x, xv.y, xf[0], xf[1]);
                bf16x4_to_fp16x2_evenodd(xv.z, xv.w, xf[2], xf[3]);
                #pragma unroll
                for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                    acc[r] = fmaf(dot8_fp16_fp8(xf, w2_arr[p][r]), sc, acc[r]);
                }
            } else {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(
                    inter_bf16 + (int64_t(tok) * 8 + ks) * INTER_LOCAL) + k_sub * 2;
                Fp16x2 xf[8];
                load_x16_to_fp16(x_u4[0], x_u4[1], xf);
                #pragma unroll
                for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                    acc[r] = fmaf(dot16_fp16_fp8(xf, w4_arr[p][r]), sc, acc[r]);
                }
            }
        }
    }

    __shared__ float s_red[4][COLS_PER_CTA];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_GROUP; ++r) {
        const float sum_r = subwave_sum_dpp<K_LANES>(acc[r]);
        if (k_sub == 0) s_red[wave][grp * ROWS_PER_GROUP + r] = sum_r;
    }
    __syncthreads();

    if (tid < COLS_PER_CTA) {
        const float tot = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
        out_f32[int64_t(tok) * hidden_size + n_cta + tid] = tot;
    }
}

template <int INTER_LOCAL, int ROWS_PER_GROUP, int NT_LOAD>
__global__ __launch_bounds__(64, (ROWS_PER_GROUP <= 2 ? 6 : 4))
void moe_fp8_g2_reduce_mrow_kernel(
    const uint16_t* __restrict__ inter_bf16,
    const uint8_t*  __restrict__ w2_fp8,
    const float*    __restrict__ s2_f32,
    const int32_t*  __restrict__ topk_ids,
    const float*    __restrict__ topk_weights,
    float*          __restrict__ out_f32,
    int32_t                      hidden_size,
    int32_t                      n_sc_l,
    int32_t                      topk
) {
    constexpr int K_LANES = (INTER_LOCAL == 64)  ? 8 :
                            (INTER_LOCAL == 128) ? 8 :
                            (INTER_LOCAL == 256) ? 16 : 32;
    constexpr int GROUPS_PER_WAVE = 64 / K_LANES;
    constexpr int COLS_PER_WAVE   = GROUPS_PER_WAVE * ROWS_PER_GROUP;

    const int tok   = blockIdx.x;
    const int lane  = threadIdx.x;
    const int grp   = lane / K_LANES;
    const int k_sub = lane & (K_LANES - 1);
    const int n0    = blockIdx.y * COLS_PER_WAVE + grp * ROWS_PER_GROUP;
    const int n_blk = (blockIdx.y * COLS_PER_WAVE) >> 7;
    const int h_sc  = hidden_size >> 7;
    const int kb    = (INTER_LOCAL == 64) ? 0 : (k_sub >> 3);

    const int32_t* tok_ids = topk_ids + int64_t(tok) * topk;
    const float*   tok_w   = topk_weights + int64_t(tok) * topk;

    int e_cur = tok_ids[0];
    [[maybe_unused]] uint2 w2_cur[ROWS_PER_GROUP];
    [[maybe_unused]] uint4 w4_cur[ROWS_PER_GROUP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_GROUP; ++r) {
        w2_cur[r] = make_uint2(0, 0);
        w4_cur[r] = make_uint4(0, 0, 0, 0);
    }
    if (e_cur >= 0) {
        const uint8_t* ew = w2_fp8 + (int64_t(e_cur) * hidden_size + n0) * INTER_LOCAL;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_GROUP; ++r) {
            if constexpr (INTER_LOCAL == 64) {
                w2_cur[r] = load_u2<NT_LOAD>(reinterpret_cast<const uint2*>(ew + int64_t(r) * 64) + k_sub);
            } else {
                w4_cur[r] = load_u4<NT_LOAD>(reinterpret_cast<const uint4*>(ew + int64_t(r) * INTER_LOCAL) + k_sub);
            }
        }
    }

    float acc[ROWS_PER_GROUP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_GROUP; ++r) acc[r] = 0.0f;

    #pragma unroll 1
    for (int ks = 0; ks < topk; ++ks) {
        int e_nxt = -1;
        [[maybe_unused]] uint2 w2_nxt[ROWS_PER_GROUP];
        [[maybe_unused]] uint4 w4_nxt[ROWS_PER_GROUP];
        if (ks + 1 < topk) {
            e_nxt = tok_ids[ks + 1];
            if (e_nxt >= 0) {
                const uint8_t* ew = w2_fp8 + (int64_t(e_nxt) * hidden_size + n0) * INTER_LOCAL;
                #pragma unroll
                for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                    if constexpr (INTER_LOCAL == 64) {
                        w2_nxt[r] = load_u2<NT_LOAD>(reinterpret_cast<const uint2*>(ew + int64_t(r) * 64) + k_sub);
                    } else {
                        w4_nxt[r] = load_u4<NT_LOAD>(reinterpret_cast<const uint4*>(ew + int64_t(r) * INTER_LOCAL) + k_sub);
                    }
                }
            }
        }

        if (e_cur >= 0) {
            const float sc = s2_f32[(int64_t(e_cur) * h_sc + n_blk) * n_sc_l + kb] * tok_w[ks];
            if constexpr (INTER_LOCAL == 64) {
                const uint4 xv = reinterpret_cast<const uint4*>(
                    inter_bf16 + (int64_t(tok) * topk + ks) * 64)[k_sub];
                Fp16x2 xf[4];
                bf16x4_to_fp16x2_evenodd(xv.x, xv.y, xf[0], xf[1]);
                bf16x4_to_fp16x2_evenodd(xv.z, xv.w, xf[2], xf[3]);
                #pragma unroll
                for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                    acc[r] = fmaf(dot8_fp16_fp8(xf, w2_cur[r]), sc, acc[r]);
                }
            } else {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(
                    inter_bf16 + (int64_t(tok) * topk + ks) * INTER_LOCAL) + k_sub * 2;
                Fp16x2 xf[8];
                load_x16_to_fp16(x_u4[0], x_u4[1], xf);
                #pragma unroll
                for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                    acc[r] = fmaf(dot16_fp16_fp8(xf, w4_cur[r]), sc, acc[r]);
                }
            }
        }
        e_cur = e_nxt;
        if (e_nxt >= 0) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_GROUP; ++r) {
                w2_cur[r] = w2_nxt[r];
                w4_cur[r] = w4_nxt[r];
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_GROUP; ++r) {
        acc[r] = subwave_sum_dpp<K_LANES>(acc[r]);
    }
    if (k_sub == 0) {
        float* dst = out_f32 + int64_t(tok) * hidden_size + n0;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_GROUP; ++r) dst[r] = acc[r];
    }
}

__global__ __launch_bounds__(64, 8)
void moe_fp8_g2_reduce_generic_kernel(
    const uint16_t* __restrict__ inter_bf16,
    const uint8_t*  __restrict__ w2_fp8,
    const float*    __restrict__ s2_f32,
    const int32_t*  __restrict__ topk_ids,
    const float*    __restrict__ topk_weights,
    float*          __restrict__ out_f32,
    int32_t                      hidden_size,
    int32_t                      inter_local,
    int32_t                      n_sc_l,
    int32_t                      topk
) {
    const int tok  = blockIdx.x;
    const int n    = blockIdx.y;
    const int lane = threadIdx.x;
    if (n >= hidden_size) return;

    const int n_blk = n >> 7;
    const int h_sc  = (hidden_size + 127) >> 7;
    float acc = 0.0f;

    const int32_t* tok_ids = topk_ids + int64_t(tok) * topk;
    const float*   tok_w   = topk_weights + int64_t(tok) * topk;

    for (int ks = 0; ks < topk; ++ks) {
        const int e = tok_ids[ks];
        if (e < 0) continue;
        const float rw = tok_w[ks];
        const uint16_t* x_row = inter_bf16 + (int64_t(tok) * topk + ks) * inter_local;
        const uint8_t*  w_row = w2_fp8 + (int64_t(e) * hidden_size + n) * inter_local;
        const float*    s_row = s2_f32 + (int64_t(e) * h_sc + n_blk) * n_sc_l;

        if ((inter_local & 15) == 0) {
            const int n_u4 = inter_local >> 4;
            const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
            const uint4* x_u4 = reinterpret_cast<const uint4*>(x_row);
            for (int k4 = lane; k4 < n_u4; k4 += 64) {
                const int kb = (k4 >> 3);
                const float sc = s_row[(kb < n_sc_l) ? kb : (n_sc_l - 1)] * rw;
                Fp16x2 xf[8];
                load_x16_to_fp16(x_u4[k4 * 2 + 0], x_u4[k4 * 2 + 1], xf);
                acc = fmaf(dot16_fp16_fp8(xf, w_u4[k4]), sc, acc);
            }
        } else {
            for (int k = lane; k < inter_local; k += 64) {
                const int kb = k >> 7;
                const float sc = s_row[(kb < n_sc_l) ? kb : (n_sc_l - 1)] * rw;
                acc = fmaf(bf16_to_f32(x_row[k]) * fp8_e4m3fn_scalar_to_f32(w_row[k]), sc, acc);
            }
        }
    }

    acc = subwave_sum_dpp<64>(acc);
    if (lane == 0) {
        out_f32[int64_t(tok) * hidden_size + n] = acc;
    }
}

// ============================================================================
// 3. Prefill Grouped G1 + SwiGLU: Exact 16 KiB XOR-Swizzled Bank-Free LDS (4 CTAs/CU!)
//    122 VGPR, 0 spills, raw-FP8 s_w + software-pipelined Gate->Up->NextK prefetch!
// ============================================================================
template <int NT_LOAD>
__global__ __launch_bounds__(256, 4)
void moe_fp8_grouped_g1_16k_mfma_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ w13_fp8,
    const float*    __restrict__ s13_f32,
    const int32_t*  __restrict__ sorted_slots,
    const int32_t*  __restrict__ tile_exp_id,
    const int32_t*  __restrict__ tile_start,
    const int32_t*  __restrict__ tile_count,
    const int32_t*  __restrict__ num_tiles_dev,
    uint16_t*       __restrict__ inter_bf16,
    int32_t                      hidden_size,
    int32_t                      inter_local,
    int32_t                      n_sc_l,
    int32_t                      topk
) {
    const int bid = blockIdx.x;
    if (bid >= num_tiles_dev[0]) return;

    const int e       = tile_exp_id[bid];
    const int t_start = tile_start[bid];
    int       t_cnt   = tile_count[bid];
    if (e < 0 || t_cnt <= 0) return;
    if (t_cnt > 32) t_cnt = 32;

    const int tid    = threadIdx.x;
    const int wave   = tid >> 6; // 0..3
    const int lane   = tid & 63;
    const int r8     = lane >> 3; // 0..7
    const int k8     = lane & 7;  // 0..7
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int n_base = blockIdx.y * 64 + wave * 16;
    const bool has_m1      = (t_cnt > 16);
    const bool wave_active = (n_base < inter_local);

    // EXACT 16,384 B LDS -> 4 CTAs/CU on gfx90a!
    __shared__ alignas(16) uint2    s_x[32][32];    // 8,192 B (even/odd FP16x4)
    __shared__ alignas(16) uint32_t s_w[4][16][32]; // 8,192 B (raw FP8, uint2-pair XOR swizzled)

    const int num_k_blks = hidden_size >> 7;
    const int h_u4       = hidden_size >> 3;
    const int h_w_u4     = hidden_size >> 4;
    const int n_blk      = (n_sc_l > 1 && wave_active) ? (n_base >> 7) : 0;

    const int64_t exp_row_base = int64_t(e) * (2 * inter_local);
    const uint4* exp_w_u4 = reinterpret_cast<const uint4*>(w13_fp8 + exp_row_base * hidden_size);
    const float* sg_ptr   = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_blk) * num_k_blks;
    const float* su_ptr   = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_sc_l + n_blk) * num_k_blks;

    const int r0 = tid >> 4;
    const int r1 = r0 + 16;
    const int xk = tid & 15;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_bf16);

    const int row0 = n_base + r8;
    const int row1 = row0 + 8;
    const bool valid_r0 = (row0 < inter_local);
    const bool valid_r1 = (row1 < inter_local);

    const int sl0  = (r0 < t_cnt) ? sorted_slots[t_start + r0] : -1;
    const int sl1  = (has_m1 && r1 < t_cnt) ? sorted_slots[t_start + r1] : -1;
    const int tok0 = (sl0 >= 0) ? ((topk == 8) ? (sl0 >> 3) : (sl0 / topk)) : -1;
    const int tok1 = (sl1 >= 0) ? ((topk == 8) ? (sl1 >> 3) : (sl1 / topk)) : -1;

    auto store_x_swiz = [&](int row, const uint4& xv) {
        Fp16x2 e0, o0, e1, o1;
        bf16x4_to_fp16x2_evenodd(xv.x, xv.y, e0, o0);
        bf16x4_to_fp16x2_evenodd(xv.z, xv.w, e1, o1);
        const int sw = row & 15;
        s_x[row][(xk * 2 + 0) ^ sw] = make_uint2(__builtin_bit_cast(uint32_t, e0), __builtin_bit_cast(uint32_t, o0));
        s_x[row][(xk * 2 + 1) ^ sw] = make_uint2(__builtin_bit_cast(uint32_t, e1), __builtin_bit_cast(uint32_t, o1));
    };

    auto store_w_swiz = [&](const uint4& w0, const uint4& w1) {
        const int c0_0 = ((k8 * 2 + 0) ^ r8) << 1;
        const int c0_1 = ((k8 * 2 + 1) ^ r8) << 1;
        const int c1_0 = ((k8 * 2 + 0) ^ (8 + r8)) << 1;
        const int c1_1 = ((k8 * 2 + 1) ^ (8 + r8)) << 1;
        *reinterpret_cast<uint2*>(&s_w[wave][r8][c0_0])     = make_uint2(w0.x, w0.y);
        *reinterpret_cast<uint2*>(&s_w[wave][r8][c0_1])     = make_uint2(w0.z, w0.w);
        *reinterpret_cast<uint2*>(&s_w[wave][8 + r8][c1_0]) = make_uint2(w1.x, w1.y);
        *reinterpret_cast<uint2*>(&s_w[wave][8 + r8][c1_1]) = make_uint2(w1.z, w1.w);
    };

    auto run_mfma = [&](Float4& tot0, Float4& tot1, float sc) {
        Float4 b0 = {0.f, 0.f, 0.f, 0.f};
        Float4 b1 = {0.f, 0.f, 0.f, 0.f};
        const int w_sub = lgrp & 1;
        const int w_hi  = lgrp >> 1;
        if (has_m1) {
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int wc2 = ((ks * 2 + w_hi) ^ lcol) << 1;
                const Fp16x4 b  = unpack4_fp8_exact_fp16x4(s_w[wave][lcol][wc2 + w_sub]);
                const int xc    = (ks * 4 + lgrp) ^ lcol;
                const uint2 au0 = s_x[lcol][xc];
                const uint2 au1 = s_x[16 + lcol][xc];
                b0 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au0), b, b0, 0, 0, 0);
                b1 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au1), b, b1, 0, 0, 0);
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int wc2 = ((ks * 2 + w_hi) ^ lcol) << 1;
                const Fp16x4 b  = unpack4_fp8_exact_fp16x4(s_w[wave][lcol][wc2 + w_sub]);
                const int xc    = (ks * 4 + lgrp) ^ lcol;
                const uint2 au0 = s_x[lcol][xc];
                b0 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au0), b, b0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) tot0[i] = fmaf(b0[i], sc, tot0[i]);
        if (has_m1) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) tot1[i] = fmaf(b1[i], sc, tot1[i]);
        }
    };

    Float4 g_tot0 = {0.f, 0.f, 0.f, 0.f};
    Float4 g_tot1 = {0.f, 0.f, 0.f, 0.f};
    Float4 u_tot0 = {0.f, 0.f, 0.f, 0.f};
    Float4 u_tot1 = {0.f, 0.f, 0.f, 0.f};

    uint4 xv0 = (tok0 >= 0) ? x_u4[int64_t(tok0) * h_u4 + xk] : make_uint4(0,0,0,0);
    uint4 xv1 = (tok1 >= 0) ? x_u4[int64_t(tok1) * h_u4 + xk] : make_uint4(0,0,0,0);
    uint4 wg0 = valid_r0 ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(row0) * h_w_u4 + k8) : make_uint4(0,0,0,0);
    uint4 wg1 = valid_r1 ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(row1) * h_w_u4 + k8) : make_uint4(0,0,0,0);

    for (int k_blk = 0; k_blk < num_k_blks; ++k_blk) {
        store_x_swiz(r0, xv0);
        if (has_m1) store_x_swiz(r1, xv1);
        if (wave_active) store_w_swiz(wg0, wg1);
        __syncthreads();

        if (wave_active) {
            uint4 wu0 = valid_r0 ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(inter_local + row0) * h_w_u4 + k_blk * 8 + k8) : make_uint4(0,0,0,0);
            uint4 wu1 = valid_r1 ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(inter_local + row1) * h_w_u4 + k_blk * 8 + k8) : make_uint4(0,0,0,0);
            run_mfma(g_tot0, g_tot1, sg_ptr[k_blk]);

            __builtin_amdgcn_wave_barrier();
            store_w_swiz(wu0, wu1);
            __builtin_amdgcn_wave_barrier();

            if (k_blk + 1 < num_k_blks) {
                const int nk = k_blk + 1;
                wg0 = valid_r0 ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(row0) * h_w_u4 + nk * 8 + k8) : make_uint4(0,0,0,0);
                wg1 = valid_r1 ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(row1) * h_w_u4 + nk * 8 + k8) : make_uint4(0,0,0,0);
                xv0 = (tok0 >= 0) ? x_u4[int64_t(tok0) * h_u4 + nk * 16 + xk] : make_uint4(0,0,0,0);
                if (has_m1) xv1 = (tok1 >= 0) ? x_u4[int64_t(tok1) * h_u4 + nk * 16 + xk] : make_uint4(0,0,0,0);
            }
            run_mfma(u_tot0, u_tot1, su_ptr[k_blk]);
        } else if (k_blk + 1 < num_k_blks) {
            const int nk = k_blk + 1;
            xv0 = (tok0 >= 0) ? x_u4[int64_t(tok0) * h_u4 + nk * 16 + xk] : make_uint4(0,0,0,0);
            if (has_m1) xv1 = (tok1 >= 0) ? x_u4[int64_t(tok1) * h_u4 + nk * 16 + xk] : make_uint4(0,0,0,0);
        }
        if (k_blk + 1 < num_k_blks) __syncthreads();
    }

    const int n = n_base + lcol;
    if (n < inter_local) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = lgrp * 4 + i;
            if (m < t_cnt) {
                const int slot = sorted_slots[t_start + m];
                if (slot >= 0) {
                    inter_bf16[int64_t(slot) * inter_local + n] =
                        f32_to_bf16_rne(silu_fast_f32(g_tot0[i]) * u_tot0[i]);
                }
            }
        }
        if (has_m1) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int m = 16 + lgrp * 4 + i;
                if (m < t_cnt) {
                    const int slot = sorted_slots[t_start + m];
                    if (slot >= 0) {
                        inter_bf16[int64_t(slot) * inter_local + n] =
                            f32_to_bf16_rne(silu_fast_f32(g_tot1[i]) * u_tot1[i]);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4. Prefill Grouped G2 + Weighted Hardware Atomic Reduce
//    - Fast path A (inter_local % 128 == 0): Padded STR=132/W_STR=34 raw-FP8 LDS
//      + LDS s_slots/s_weights + N_TILES in {1 (N=64), 2 (N=128)} + unsafeAtomicAdd
//    - Fast path B (inter_local == 64, TP8): Single-shot bk=64 FP16 MFMA + unsafeAtomicAdd
//    - Generic path C: Any inter_local multiple of 16
// ============================================================================
template <int NT_LOAD, int N_TILES>
__global__ __launch_bounds__(256, 3)
void moe_fp8_grouped_g2_k128_mfma_kernel(
    const uint16_t* __restrict__ inter_bf16,
    const uint8_t*  __restrict__ w2_fp8,
    const float*    __restrict__ s2_f32,
    const int32_t*  __restrict__ sorted_slots,
    const float*    __restrict__ topk_weights,
    const int32_t*  __restrict__ tile_exp_id,
    const int32_t*  __restrict__ tile_start,
    const int32_t*  __restrict__ tile_count,
    const int32_t*  __restrict__ num_tiles_dev,
    float*          __restrict__ out_f32,
    int32_t                      hidden_size,
    int32_t                      inter_local,
    int32_t                      n_sc_l,
    int32_t                      topk
) {
    const int bid = blockIdx.x;
    if (bid >= num_tiles_dev[0]) return;
    const int e       = tile_exp_id[bid];
    const int t_start = tile_start[bid];
    int       t_cnt   = tile_count[bid];
    if (e < 0 || t_cnt <= 0) return;
    if (t_cnt > 32) t_cnt = 32;

    constexpr int N_CTA = 64 * N_TILES;
    constexpr int X_STR = 132;
    constexpr int W_STR = 34;

    const int tid    = threadIdx.x;
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int n_base = blockIdx.y * N_CTA + wave * (16 * N_TILES);
    const int n_blk  = n_base >> 7;
    const int h_sc   = hidden_size >> 7;
    const bool has_m1 = (t_cnt > 16);

    __shared__ int32_t  s_slots[32];
    __shared__ float    s_weights[32];
    __shared__ alignas(16) uint16_t s_x[32][X_STR];
    __shared__ alignas(16) uint32_t s_w[4][16][W_STR];

    if (tid < 32) {
        if (tid < t_cnt) {
            const int sl   = sorted_slots[t_start + tid];
            s_slots[tid]   = sl;
            s_weights[tid] = (sl >= 0) ? topk_weights[sl] : 0.0f;
        } else {
            s_slots[tid]   = -1;
            s_weights[tid] = 0.0f;
        }
    }
    __syncthreads();

    const int num_k_blks = inter_local >> 7;
    const uint8_t* exp_w2 = w2_fp8 + int64_t(e) * hidden_size * inter_local;
    const float* s_ptr    = s2_f32 + (int64_t(e) * h_sc + n_blk) * n_sc_l;

    const int r0 = tid >> 4;
    const int r1 = r0 + 16;
    const int xk = tid & 15;
    const int r8 = lane >> 3;
    const int k8 = lane & 7;

    const int slot0 = (r0 < t_cnt) ? s_slots[r0] : -1;
    const int slot1 = (has_m1 && r1 < t_cnt) ? s_slots[r1] : -1;

    auto load_x_kb = [&](int sl, int k_off) -> uint4 {
        if (sl < 0) return make_uint4(0,0,0,0);
        return reinterpret_cast<const uint4*>(inter_bf16 + int64_t(sl) * inter_local + k_off)[xk];
    };
    auto store_x_eo = [&](int row, const uint4& xv) {
        Fp16x2 e0, o0, e1, o1;
        bf16x4_to_fp16x2_evenodd(xv.x, xv.y, e0, o0);
        bf16x4_to_fp16x2_evenodd(xv.z, xv.w, e1, o1);
        *reinterpret_cast<uint2*>(&s_x[row][xk * 8 + 0]) =
            make_uint2(__builtin_bit_cast(uint32_t, e0), __builtin_bit_cast(uint32_t, o0));
        *reinterpret_cast<uint2*>(&s_x[row][xk * 8 + 4]) =
            make_uint2(__builtin_bit_cast(uint32_t, e1), __builtin_bit_cast(uint32_t, o1));
    };
    auto store_w_raw = [&](const uint4& w0, const uint4& w1) {
        *reinterpret_cast<uint2*>(&s_w[wave][r8][k8 * 4 + 0])     = make_uint2(w0.x, w0.y);
        *reinterpret_cast<uint2*>(&s_w[wave][r8][k8 * 4 + 2])     = make_uint2(w0.z, w0.w);
        *reinterpret_cast<uint2*>(&s_w[wave][8 + r8][k8 * 4 + 0]) = make_uint2(w1.x, w1.y);
        *reinterpret_cast<uint2*>(&s_w[wave][8 + r8][k8 * 4 + 2]) = make_uint2(w1.z, w1.w);
    };
    auto load_w2_pair = [&](int row_off, int k_off, uint4& w0, uint4& w1) {
        const int row0 = n_base + row_off + r8;
        const int row1 = row0 + 8;
        w0 = load_u4<NT_LOAD>(reinterpret_cast<const uint4*>(exp_w2 + int64_t(row0) * inter_local + k_off) + k8);
        w1 = load_u4<NT_LOAD>(reinterpret_cast<const uint4*>(exp_w2 + int64_t(row1) * inter_local + k_off) + k8);
    };
    auto run_mfma = [&](Float4& tot0, Float4& tot1, float sc) {
        Float4 b0 = {0.f,0.f,0.f,0.f}, b1 = {0.f,0.f,0.f,0.f};
        if (has_m1) {
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const Fp16x4 b  = unpack4_fp8_exact_fp16x4(s_w[wave][lcol][ks * 4 + lgrp]);
                const int k_lds = ks * 16 + lgrp * 4;
                const uint2 au0 = *reinterpret_cast<const uint2*>(&s_x[lcol][k_lds]);
                const uint2 au1 = *reinterpret_cast<const uint2*>(&s_x[16 + lcol][k_lds]);
                b0 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au0), b, b0, 0, 0, 0);
                b1 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au1), b, b1, 0, 0, 0);
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const Fp16x4 b  = unpack4_fp8_exact_fp16x4(s_w[wave][lcol][ks * 4 + lgrp]);
                const int k_lds = ks * 16 + lgrp * 4;
                const uint2 au0 = *reinterpret_cast<const uint2*>(&s_x[lcol][k_lds]);
                b0 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au0), b, b0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) tot0[i] = fmaf(b0[i], sc, tot0[i]);
        if (has_m1) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) tot1[i] = fmaf(b1[i], sc, tot1[i]);
        }
    };

    Float4 acc0[N_TILES], acc1[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) { acc0[nt] = {0,0,0,0}; acc1[nt] = {0,0,0,0}; }

    uint4 xv0 = load_x_kb(slot0, 0);
    uint4 xv1 = has_m1 ? load_x_kb(slot1, 0) : make_uint4(0,0,0,0);
    uint4 wc0, wc1;
    load_w2_pair(0, 0, wc0, wc1);

    for (int kb = 0; kb < num_k_blks; ++kb) {
        const float sc = s_ptr[(kb < n_sc_l) ? kb : (n_sc_l - 1)];
        store_x_eo(r0, xv0);
        if (has_m1) store_x_eo(r1, xv1);
        store_w_raw(wc0, wc1);
        __syncthreads();

        if constexpr (N_TILES == 1) {
            if (kb + 1 < num_k_blks) {
                const int nk = (kb + 1) * 128;
                xv0 = load_x_kb(slot0, nk);
                if (has_m1) xv1 = load_x_kb(slot1, nk);
                load_w2_pair(0, nk, wc0, wc1);
            }
            run_mfma(acc0[0], acc1[0], sc);
        } else {
            uint4 wn0, wn1;
            load_w2_pair(16, kb * 128, wn0, wn1);
            run_mfma(acc0[0], acc1[0], sc);
            __builtin_amdgcn_wave_barrier();
            store_w_raw(wn0, wn1);
            __builtin_amdgcn_wave_barrier();

            if (kb + 1 < num_k_blks) {
                const int nk = (kb + 1) * 128;
                xv0 = load_x_kb(slot0, nk);
                if (has_m1) xv1 = load_x_kb(slot1, nk);
                load_w2_pair(0, nk, wc0, wc1);
            }
            run_mfma(acc0[1], acc1[1], sc);
        }
        if (kb + 1 < num_k_blks) __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int n = n_base + nt * 16 + lcol;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = lgrp * 4 + i;
            if (m < t_cnt && s_slots[m] >= 0) {
                const int tok = (topk == 8) ? (s_slots[m] >> 3) : (s_slots[m] / topk);
                unsafeAtomicAdd(&out_f32[int64_t(tok) * hidden_size + n], acc0[nt][i] * s_weights[m]);
            }
        }
        if (has_m1) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int m = 16 + lgrp * 4 + i;
                if (m < t_cnt && s_slots[m] >= 0) {
                    const int tok = (topk == 8) ? (s_slots[m] >> 3) : (s_slots[m] / topk);
                    unsafeAtomicAdd(&out_f32[int64_t(tok) * hidden_size + n], acc1[nt][i] * s_weights[m]);
                }
            }
        }
    }
}

template <int NT_LOAD>
__global__ __launch_bounds__(256, 4)
void moe_fp8_grouped_g2_bk64_mfma_kernel(
    const uint16_t* __restrict__ inter_bf16,
    const uint8_t*  __restrict__ w2_fp8,
    const float*    __restrict__ s2_f32,
    const int32_t*  __restrict__ sorted_slots,
    const float*    __restrict__ topk_weights,
    const int32_t*  __restrict__ tile_exp_id,
    const int32_t*  __restrict__ tile_start,
    const int32_t*  __restrict__ tile_count,
    const int32_t*  __restrict__ num_tiles_dev,
    float*          __restrict__ out_f32,
    int32_t                      hidden_size,
    int32_t                      n_sc_l,
    int32_t                      topk
) {
    const int bid = blockIdx.x;
    if (bid >= num_tiles_dev[0]) return;
    const int e       = tile_exp_id[bid];
    const int t_start = tile_start[bid];
    int       t_cnt   = tile_count[bid];
    if (e < 0 || t_cnt <= 0) return;
    if (t_cnt > 32) t_cnt = 32;

    constexpr int X_STR = 68; // 68 halfs = 136B (8B aligned, 0 bank conflicts!)
    constexpr int W_STR = 18; // 18 uint32 = 72B (8B aligned, 0 bank conflicts!)

    const int tid    = threadIdx.x;
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int n_base = blockIdx.y * 64 + wave * 16;
    const int n_blk  = n_base >> 7;
    const int h_sc   = hidden_size >> 7;
    const bool has_m1 = (t_cnt > 16);

    __shared__ int32_t  s_slots[32];
    __shared__ float    s_weights[32];
    __shared__ alignas(16) uint16_t s_x[32][X_STR];
    __shared__ alignas(16) uint32_t s_w[4][16][W_STR];

    if (tid < 32) {
        if (tid < t_cnt) {
            const int sl   = sorted_slots[t_start + tid];
            s_slots[tid]   = sl;
            s_weights[tid] = (sl >= 0) ? topk_weights[sl] : 0.0f;
        } else {
            s_slots[tid]   = -1;
            s_weights[tid] = 0.0f;
        }
    }
    __syncthreads();

    const int xr32 = tid >> 3;
    const int xk8  = tid & 7;
    if (xr32 < 16 || has_m1) {
        uint4 xv = make_uint4(0,0,0,0);
        if (xr32 < t_cnt && s_slots[xr32] >= 0) {
            xv = reinterpret_cast<const uint4*>(inter_bf16 + int64_t(s_slots[xr32]) * 64)[xk8];
        }
        Fp16x2 e0, o0, e1, o1;
        bf16x4_to_fp16x2_evenodd(xv.x, xv.y, e0, o0);
        bf16x4_to_fp16x2_evenodd(xv.z, xv.w, e1, o1);
        *reinterpret_cast<uint2*>(&s_x[xr32][xk8 * 8 + 0]) =
            make_uint2(__builtin_bit_cast(uint32_t, e0), __builtin_bit_cast(uint32_t, o0));
        *reinterpret_cast<uint2*>(&s_x[xr32][xk8 * 8 + 4]) =
            make_uint2(__builtin_bit_cast(uint32_t, e1), __builtin_bit_cast(uint32_t, o1));
    }

    const uint8_t* exp_w2 = w2_fp8 + int64_t(e) * hidden_size * 64;
    const int r16 = lane >> 2;
    const int k4  = lane & 3;
    const uint4 wv = load_u4<NT_LOAD>(
        reinterpret_cast<const uint4*>(exp_w2 + int64_t(n_base + r16) * 64) + k4);
    *reinterpret_cast<uint2*>(&s_w[wave][r16][k4 * 4 + 0]) = make_uint2(wv.x, wv.y);
    *reinterpret_cast<uint2*>(&s_w[wave][r16][k4 * 4 + 2]) = make_uint2(wv.z, wv.w);
    __syncthreads();

    Float4 b0 = {0.f,0.f,0.f,0.f}, b1 = {0.f,0.f,0.f,0.f};
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const Fp16x4 b  = unpack4_fp8_exact_fp16x4(s_w[wave][lcol][ks * 4 + lgrp]);
        const int k_lds = ks * 16 + lgrp * 4;
        const uint2 au0 = *reinterpret_cast<const uint2*>(&s_x[lcol][k_lds]);
        b0 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au0), b, b0, 0, 0, 0);
        if (has_m1) {
            const uint2 au1 = *reinterpret_cast<const uint2*>(&s_x[16 + lcol][k_lds]);
            b1 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au1), b, b1, 0, 0, 0);
        }
    }

    const float sc = s2_f32[(int64_t(e) * h_sc + n_blk) * n_sc_l];
    const int n = n_base + lcol;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = lgrp * 4 + i;
        if (m < t_cnt && s_slots[m] >= 0) {
            const int tok = (topk == 8) ? (s_slots[m] >> 3) : (s_slots[m] / topk);
            unsafeAtomicAdd(&out_f32[int64_t(tok) * hidden_size + n], (b0[i] * sc) * s_weights[m]);
        }
    }
    if (has_m1) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = 16 + lgrp * 4 + i;
            if (m < t_cnt && s_slots[m] >= 0) {
                const int tok = (topk == 8) ? (s_slots[m] >> 3) : (s_slots[m] / topk);
                unsafeAtomicAdd(&out_f32[int64_t(tok) * hidden_size + n], (b1[i] * sc) * s_weights[m]);
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void moe_fp8_grouped_g2_generic_kernel(
    const uint16_t* __restrict__ inter_bf16,
    const uint8_t*  __restrict__ w2_fp8,
    const float*    __restrict__ s2_f32,
    const int32_t*  __restrict__ sorted_slots,
    const float*    __restrict__ topk_weights,
    const int32_t*  __restrict__ tile_exp_id,
    const int32_t*  __restrict__ tile_start,
    const int32_t*  __restrict__ tile_count,
    const int32_t*  __restrict__ num_tiles_dev,
    float*          __restrict__ out_f32,
    int32_t                      hidden_size,
    int32_t                      inter_local,
    int32_t                      n_sc_l,
    int32_t                      topk
) {
    const int bid = blockIdx.x;
    if (bid >= num_tiles_dev[0]) return;
    const int e       = tile_exp_id[bid];
    const int t_start = tile_start[bid];
    int       t_cnt   = tile_count[bid];
    if (e < 0 || t_cnt <= 0) return;
    if (t_cnt > 32) t_cnt = 32;

    const int n = blockIdx.y * 4 + (threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    if (n >= hidden_size) return;

    const int n_blk = n >> 7;
    const int h_sc  = (hidden_size + 127) >> 7;
    const uint8_t* w_row = w2_fp8 + (int64_t(e) * hidden_size + n) * inter_local;
    const float*   s_row = s2_f32 + (int64_t(e) * h_sc + n_blk) * n_sc_l;

    for (int m = 0; m < t_cnt; ++m) {
        const int slot = sorted_slots[t_start + m];
        if (slot < 0) continue;
        const int tok  = (topk == 8) ? (slot >> 3) : (slot / topk);
        const float rw = topk_weights[slot];
        const uint16_t* x_row = inter_bf16 + int64_t(slot) * inter_local;
        float acc = 0.0f;
        for (int k = lane; k < inter_local; k += 64) {
            const int kb = k >> 7;
            const float sc = s_row[(kb < n_sc_l) ? kb : (n_sc_l - 1)];
            acc = fmaf(bf16_to_f32(x_row[k]) * fp8_e4m3fn_scalar_to_f32(w_row[k]), sc, acc);
        }
        acc = subwave_sum_dpp<64>(acc);
        if (lane == 0) {
            unsafeAtomicAdd(&out_f32[int64_t(tok) * hidden_size + n], acc * rw);
        }
    }
}

} // namespace sybila_moe_fp8_k

// ============================================================================
// Extern "C" Entry Points (Exact signatures matching include/sybila/ops.h)
// ============================================================================

namespace sybila_moe_fp8 {

using U32x4 = uint32_t __attribute__((ext_vector_type(4)));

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
__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}
__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rne(float a, float b) {
    return uint32_t(f32_to_bf16_rne(a)) | (uint32_t(f32_to_bf16_rne(b)) << 16);
}
__device__ __forceinline__ float silu_f32(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ uint4 nt_load_u4(const uint4* ptr) {
    U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void atomic_store_f32_release_agent(float* p, float v) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    __hip_atomic_store(reinterpret_cast<uint32_t*>(p), u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ float atomic_load_f32_acquire_agent(const float* p) {
    uint32_t u = __hip_atomic_load(reinterpret_cast<const uint32_t*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    return __builtin_bit_cast(float, u);
}
__device__ __forceinline__ float dpp_readlane_f32(float v, int lane) {
    int iv = __builtin_bit_cast(int, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(iv, lane));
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
__device__ __forceinline__ float wave64_sum_dpp(float v) {
    v = group8_sum_dpp(v);
    int i3 = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(i3, 0x140, 0xF, 0xF, true));
    return (dpp_readlane_f32(v, 0) + dpp_readlane_f32(v, 16)) +
           (dpp_readlane_f32(v, 32) + dpp_readlane_f32(v, 48));
}
__device__ __forceinline__ void unpack8_bf16_u4(uint4 v, float out[8]) {
    out[0] = bf16_lo_f32(v.x); out[1] = bf16_hi_f32(v.x);
    out[2] = bf16_lo_f32(v.y); out[3] = bf16_hi_f32(v.y);
    out[4] = bf16_lo_f32(v.z); out[5] = bf16_hi_f32(v.z);
    out[6] = bf16_lo_f32(v.w); out[7] = bf16_hi_f32(v.w);
}
__device__ __forceinline__ float dot8_f32_bf16_u4(const float w[8], uint4 a, float acc) {
    acc = fmaf(bf16_lo_f32(a.x), w[0], acc); acc = fmaf(bf16_hi_f32(a.x), w[1], acc);
    acc = fmaf(bf16_lo_f32(a.y), w[2], acc); acc = fmaf(bf16_hi_f32(a.y), w[3], acc);
    acc = fmaf(bf16_lo_f32(a.z), w[4], acc); acc = fmaf(bf16_hi_f32(a.z), w[5], acc);
    acc = fmaf(bf16_lo_f32(a.w), w[6], acc); acc = fmaf(bf16_hi_f32(a.w), w[7], acc);
    return acc;
}

// ============================================================================
// 5. Shared Expert Gate Multiply & 2-Launch Fused Shared Expert (2048 + generic)
// ============================================================================
__global__ __launch_bounds__(256)
void shared_expert_gate_mul_2048_kernel(
    const uint4* __restrict__ x_bf16_u4,
    const uint4* __restrict__ gate_w_u4,
    uint4*       __restrict__ shared_u4
) {
    const int tok  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const uint4 xv = x_bf16_u4[int64_t(tok) * 256 + tid];
    const uint4 wv = gate_w_u4[tid];
    float dot = 0.0f;
    dot = fmaf(bf16_lo_f32(xv.x), bf16_lo_f32(wv.x), dot);
    dot = fmaf(bf16_hi_f32(xv.x), bf16_hi_f32(wv.x), dot);
    dot = fmaf(bf16_lo_f32(xv.y), bf16_lo_f32(wv.y), dot);
    dot = fmaf(bf16_hi_f32(xv.y), bf16_hi_f32(wv.y), dot);
    dot = fmaf(bf16_lo_f32(xv.z), bf16_lo_f32(wv.z), dot);
    dot = fmaf(bf16_hi_f32(xv.z), bf16_hi_f32(wv.z), dot);
    dot = fmaf(bf16_lo_f32(xv.w), bf16_lo_f32(wv.w), dot);
    dot = fmaf(bf16_hi_f32(xv.w), bf16_hi_f32(wv.w), dot);
    dot = wave64_sum_dpp(dot);

    __shared__ float s_w[4];
    if (lane == 0) s_w[wave] = dot;
    __syncthreads();

    const float g = sigmoid_f32((s_w[0] + s_w[1]) + (s_w[2] + s_w[3]));
    const uint4 sv = shared_u4[int64_t(tok) * 256 + tid];
    uint4 ov;
    ov.x = f32x2_to_bf16x2_rne(bf16_lo_f32(sv.x) * g, bf16_hi_f32(sv.x) * g);
    ov.y = f32x2_to_bf16x2_rne(bf16_lo_f32(sv.y) * g, bf16_hi_f32(sv.y) * g);
    ov.z = f32x2_to_bf16x2_rne(bf16_lo_f32(sv.z) * g, bf16_hi_f32(sv.z) * g);
    ov.w = f32x2_to_bf16x2_rne(bf16_lo_f32(sv.w) * g, bf16_hi_f32(sv.w) * g);
    shared_u4[int64_t(tok) * 256 + tid] = ov;
}

__global__ __launch_bounds__(256)
void shared_expert_gate_mul_generic_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ gate_w_bf16,
    uint16_t*       __restrict__ shared_out_bf16,
    int32_t hidden_size
) {
    const int tok  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const uint16_t* x_row = x_bf16 + int64_t(tok) * hidden_size;
    float dot = 0.0f;
    for (int d = tid; d < hidden_size; d += 256) {
        dot = fmaf(bf16_to_f32(x_row[d]), bf16_to_f32(gate_w_bf16[d]), dot);
    }
    dot = wave64_sum_dpp(dot);

    __shared__ float s_w[4];
    if (lane == 0) s_w[wave] = dot;
    __syncthreads();

    const float g = sigmoid_f32((s_w[0] + s_w[1]) + (s_w[2] + s_w[3]));
    uint16_t* o_row = shared_out_bf16 + int64_t(tok) * hidden_size;
    for (int d = tid; d < hidden_size; d += 256) {
        o_row[d] = f32_to_bf16_rne(bf16_to_f32(o_row[d]) * g);
    }
}

__device__ float g_syb_shared_gate_val[8];

template <int M_FIXED>
__global__ __launch_bounds__(256, 4)
void shared_gu_swiglu_plus_gate_2048_kernel(
    const uint4* __restrict__ x_bf16_u4,
    const uint4* __restrict__ shared_gu_u4,
    const uint4* __restrict__ shared_gate_u4,
    uint16_t*    __restrict__ inter_scratch,
    int32_t M,
    int32_t inter_local
) {
    constexpr int M_MAX = (M_FIXED > 0) ? M_FIXED : 8;
    const int n     = int(blockIdx.x);
    const int tid   = int(threadIdx.x);
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int m_eff = (M_FIXED > 0) ? M_FIXED : M;
    if constexpr (M_FIXED > 0) (void)M;

    __shared__ float s_g[4 * M_MAX];
    __shared__ float s_u[4 * M_MAX];

    if (n < inter_local) {
        float gf[8], uf[8];
        unpack8_bf16_u4(nt_load_u4(shared_gu_u4 + int64_t(n) * 256 + tid), gf);
        unpack8_bf16_u4(nt_load_u4(shared_gu_u4 + int64_t(inter_local + n) * 256 + tid), uf);

        float acc_g[M_MAX], acc_u[M_MAX];
        for (int m = 0; m < m_eff; ++m) {
            const uint4 xv = x_bf16_u4[int64_t(m) * 256 + tid];
            acc_g[m] = dot8_f32_bf16_u4(gf, xv, 0.0f);
            acc_u[m] = dot8_f32_bf16_u4(uf, xv, 0.0f);
        }
        for (int m = 0; m < m_eff; ++m) {
            float gs = wave64_sum_dpp(acc_g[m]);
            float us = wave64_sum_dpp(acc_u[m]);
            if (lane == 0) {
                s_g[wave * M_MAX + m] = gs;
                s_u[wave * M_MAX + m] = us;
            }
        }
        __syncthreads();
        if (tid < m_eff) {
            const float g = (s_g[0 * M_MAX + tid] + s_g[1 * M_MAX + tid]) + (s_g[2 * M_MAX + tid] + s_g[3 * M_MAX + tid]);
            const float u = (s_u[0 * M_MAX + tid] + s_u[1 * M_MAX + tid]) + (s_u[2 * M_MAX + tid] + s_u[3 * M_MAX + tid]);
            inter_scratch[int64_t(tid) * inter_local + n] = f32_to_bf16_rne(silu_f32(g) * u);
        }
    } else {
        float wf[8];
        unpack8_bf16_u4(nt_load_u4(shared_gate_u4 + tid), wf);
        float acc_g[M_MAX];
        for (int m = 0; m < m_eff; ++m) {
            acc_g[m] = dot8_f32_bf16_u4(wf, x_bf16_u4[int64_t(m) * 256 + tid], 0.0f);
        }
        for (int m = 0; m < m_eff; ++m) {
            float gs = wave64_sum_dpp(acc_g[m]);
            if (lane == 0) s_g[wave * M_MAX + m] = gs;
        }
        __syncthreads();
        if (tid < m_eff) {
            const float dot = (s_g[0 * M_MAX + tid] + s_g[1 * M_MAX + tid]) + (s_g[2 * M_MAX + tid] + s_g[3 * M_MAX + tid]);
            atomic_store_f32_release_agent(&g_syb_shared_gate_val[tid], sigmoid_f32(dot));
        }
    }
}

template <int INTER_LOCAL, int M_FIXED>
__global__ __launch_bounds__(64, 8)
void shared_dn_scaled_2048_kernel(
    const uint4* __restrict__ inter_u4,
    const uint4* __restrict__ shared_dn_u4,
    uint16_t*    __restrict__ shared_out,
    int32_t M
) {
    constexpr int K8            = INTER_LOCAL / 8;
    constexpr int ROWS_PER_WAVE = 64 / K8;
    constexpr int M_MAX         = (M_FIXED > 0) ? M_FIXED : 8;

    const int lane        = int(threadIdx.x);
    const int row_in_wave = lane / K8;
    const int k_sub       = lane & (K8 - 1);
    const int col         = int(blockIdx.x) * ROWS_PER_WAVE + row_in_wave;
    const int m_eff       = (M_FIXED > 0) ? M_FIXED : M;
    if constexpr (M_FIXED > 0) (void)M;

    float g_lane = (lane < m_eff) ? atomic_load_f32_acquire_agent(&g_syb_shared_gate_val[lane]) : 0.0f;

    float wf[8];
    unpack8_bf16_u4(nt_load_u4(shared_dn_u4 + int64_t(col) * K8 + k_sub), wf);

    float acc[M_MAX];
    for (int m = 0; m < m_eff; ++m) {
        acc[m] = dot8_f32_bf16_u4(wf, inter_u4[int64_t(m) * K8 + k_sub], 0.0f);
    }

    for (int m = 0; m < m_eff; ++m) {
        float v = acc[m];
        if constexpr (K8 >= 64) v += __shfl_xor(v, 32, 64);
        if constexpr (K8 >= 32) v += __shfl_xor(v, 16, 64);
        if constexpr (K8 >= 16) v += __shfl_xor(v, 8, 64);
        v += __shfl_xor(v, 4, 64);
        v += __shfl_xor(v, 2, 64);
        v += __shfl_xor(v, 1, 64);
        const float gm = __shfl(g_lane, m, 64);
        if (k_sub == 0) shared_out[int64_t(m) * 2048 + col] = f32_to_bf16_rne(v * gm);
    }
}

__global__ __launch_bounds__(64, 8)
void shared_dn_scaled_generic_kernel(
    const uint16_t* __restrict__ inter_u16,
    const uint16_t* __restrict__ shared_dn_u16,
    uint16_t*       __restrict__ shared_out,
    int32_t M,
    int32_t hidden_size,
    int32_t inter_local
) {
    const int col  = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    if (col >= hidden_size) return;

    float g_lane = (lane < M) ? atomic_load_f32_acquire_agent(&g_syb_shared_gate_val[lane]) : 0.0f;
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    const uint16_t* dn_row = shared_dn_u16 + int64_t(col) * inter_local;
    for (int k = lane; k < inter_local; k += 64) {
        const float w = bf16_to_f32(dn_row[k]);
        for (int m = 0; m < M; ++m) {
            acc[m] = fmaf(bf16_to_f32(inter_u16[int64_t(m) * inter_local + k]), w, acc[m]);
        }
    }
    for (int m = 0; m < M; ++m) {
        const float v  = wave64_sum_dpp(acc[m]);
        const float gm = __shfl(g_lane, m, 64);
        if (lane == 0) shared_out[int64_t(m) * hidden_size + col] = f32_to_bf16_rne(v * gm);
    }
}

__global__ __launch_bounds__(256)
void shared_gu_swiglu_generic_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ shared_gu_bf16,
    uint16_t*       __restrict__ inter_scratch,
    int32_t num_tokens,
    int32_t hidden_size,
    int32_t inter_local
) {
    const int tok  = int(blockIdx.x);
    const int n    = int(blockIdx.y);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    if (tok >= num_tokens || n >= inter_local) return;

    const uint16_t* x_row = x_bf16 + int64_t(tok) * hidden_size;
    const uint16_t* g_row = shared_gu_bf16 + int64_t(n) * hidden_size;
    const uint16_t* u_row = shared_gu_bf16 + int64_t(inter_local + n) * hidden_size;

    float g_acc = 0.0f, u_acc = 0.0f;
    for (int k = tid; k < hidden_size; k += 256) {
        const float xv = bf16_to_f32(x_row[k]);
        g_acc = fmaf(xv, bf16_to_f32(g_row[k]), g_acc);
        u_acc = fmaf(xv, bf16_to_f32(u_row[k]), u_acc);
    }
    g_acc = wave64_sum_dpp(g_acc);
    u_acc = wave64_sum_dpp(u_acc);

    __shared__ float sg[4], su[4];
    if (lane == 0) { sg[wave] = g_acc; su[wave] = u_acc; }
    __syncthreads();
    if (tid == 0) {
        const float g = (sg[0] + sg[1]) + (sg[2] + sg[3]);
        const float u = (su[0] + su[1]) + (su[2] + su[3]);
        inter_scratch[int64_t(tok) * inter_local + n] = f32_to_bf16_rne(silu_f32(g) * u);
    }
}

template <int INTER_LOCAL>
static void launch_shared_dn_scaled_2048(
    const uint4* inter_u4, const uint4* shared_dn_u4, uint16_t* shared_out,
    int32_t M, hipStream_t stream
) {
    constexpr int ROWS_PER_WAVE = 64 / (INTER_LOCAL / 8);
    const dim3 grid(static_cast<unsigned>(2048 / ROWS_PER_WAVE));
    switch (M) {
        case 1: shared_dn_scaled_2048_kernel<INTER_LOCAL, 1><<<grid, 64, 0, stream>>>(inter_u4, shared_dn_u4, shared_out, M); return;
        case 2: shared_dn_scaled_2048_kernel<INTER_LOCAL, 2><<<grid, 64, 0, stream>>>(inter_u4, shared_dn_u4, shared_out, M); return;
        case 3: shared_dn_scaled_2048_kernel<INTER_LOCAL, 3><<<grid, 64, 0, stream>>>(inter_u4, shared_dn_u4, shared_out, M); return;
        case 4: shared_dn_scaled_2048_kernel<INTER_LOCAL, 4><<<grid, 64, 0, stream>>>(inter_u4, shared_dn_u4, shared_out, M); return;
        default: shared_dn_scaled_2048_kernel<INTER_LOCAL, 0><<<grid, 64, 0, stream>>>(inter_u4, shared_dn_u4, shared_out, M); return;
    }
}

} // namespace sybila_moe_fp8

namespace sybila::kernels::cdna {

void sybila_moe_fp8_g1_swiglu(
    const void*    x_bf16,
    const uint8_t* w13_fp8,
    const float*   s13_f32,
    const int32_t* topk_ids,
    void*          inter_bf16,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        inter_local,
    int32_t        n_sc_l,
    int32_t        topk,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || inter_local <= 0 || hidden_size <= 0 || n_sc_l <= 0 || topk <= 0 ||
        x_bf16 == nullptr || w13_fp8 == nullptr || s13_f32 == nullptr ||
        topk_ids == nullptr || inter_bf16 == nullptr) return;
    if ((hidden_size & 127) != 0) return;
    const int64_t total_slots = int64_t(num_tokens) * int64_t(topk);
    if (total_slots <= 0 || total_slots > 0x7FFFFFFFLL) return;
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x_bf16);
    uint16_t*       i_u16 = reinterpret_cast<uint16_t*>(inter_bf16);
    const dim3 grid(static_cast<unsigned>(total_slots), static_cast<unsigned>(inter_local));
    const dim3 block(64);

    if (hidden_size == 2048) {
        if (num_tokens <= 4) {
            sybila_moe_fp8_k::moe_fp8_g1_swiglu_h2048_kernel<1><<<grid, block, 0, stream>>>(
                x_u16, w13_fp8, s13_f32, topk_ids, i_u16, inter_local, n_sc_l, topk);
        } else {
            sybila_moe_fp8_k::moe_fp8_g1_swiglu_h2048_kernel<0><<<grid, block, 0, stream>>>(
                x_u16, w13_fp8, s13_f32, topk_ids, i_u16, inter_local, n_sc_l, topk);
        }
        return;
    }

    if (num_tokens <= 4) {
        sybila_moe_fp8_k::moe_fp8_g1_swiglu_k128_kernel<1><<<grid, block, 0, stream>>>(
            x_u16, w13_fp8, s13_f32, topk_ids, i_u16, hidden_size, inter_local, n_sc_l, topk);
    } else {
        sybila_moe_fp8_k::moe_fp8_g1_swiglu_k128_kernel<0><<<grid, block, 0, stream>>>(
            x_u16, w13_fp8, s13_f32, topk_ids, i_u16, hidden_size, inter_local, n_sc_l, topk);
    }
}

// Decode FP8 G2 + Reduce: skips eid < 0 without reading expert weights and
// ALWAYS writes 0.0f to out_f32[tok, :] when all topk experts are < 0 (EP safe).
void sybila_moe_fp8_g2_reduce(
    const void*    inter_bf16,
    const uint8_t* w2_fp8,
    const float*   s2_f32,
    const int32_t* topk_ids,
    const float*   topk_weights,
    float*         out_f32,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        inter_local,
    int32_t        n_sc_l,
    int32_t        topk,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || inter_local <= 0 || hidden_size <= 0 || n_sc_l <= 0 || topk <= 0 ||
        inter_bf16 == nullptr || w2_fp8 == nullptr || s2_f32 == nullptr ||
        topk_ids == nullptr || topk_weights == nullptr || out_f32 == nullptr) return;
    const uint16_t* i_u16 = reinterpret_cast<const uint16_t*>(inter_bf16);

    if ((hidden_size & 127) == 0) {
        if (topk == 8 && num_tokens <= 4) {
            const dim3 block(256);
            switch (inter_local) {
                case 64:
                    sybila_moe_fp8_k::moe_fp8_g2_reduce_parexp4w_topk8_kernel<64, 2, 1>
                        <<<dim3(num_tokens, hidden_size / 16), block, 0, stream>>>(
                            i_u16, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, n_sc_l);
                    return;
                case 128:
                    sybila_moe_fp8_k::moe_fp8_g2_reduce_parexp4w_topk8_kernel<128, 2, 1>
                        <<<dim3(num_tokens, hidden_size / 16), block, 0, stream>>>(
                            i_u16, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, n_sc_l);
                    return;
                case 256:
                    sybila_moe_fp8_k::moe_fp8_g2_reduce_parexp4w_topk8_kernel<256, 2, 1>
                        <<<dim3(num_tokens, hidden_size / 8), block, 0, stream>>>(
                            i_u16, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, n_sc_l);
                    return;
                case 512:
                    sybila_moe_fp8_k::moe_fp8_g2_reduce_parexp4w_topk8_kernel<512, 2, 1>
                        <<<dim3(num_tokens, hidden_size / 4), block, 0, stream>>>(
                            i_u16, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, n_sc_l);
                    return;
                default: break;
            }
        }

        const dim3 block(64);
        const bool use_r4 = (num_tokens >= 12);
        switch (inter_local) {
            case 64:
                sybila_moe_fp8_k::moe_fp8_g2_reduce_mrow_kernel<64, 2, 0>
                    <<<dim3(num_tokens, hidden_size / 16), block, 0, stream>>>(
                        i_u16, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, n_sc_l, topk);
                return;
            case 128:
                sybila_moe_fp8_k::moe_fp8_g2_reduce_mrow_kernel<128, 2, 0>
                    <<<dim3(num_tokens, hidden_size / 16), block, 0, stream>>>(
                        i_u16, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, n_sc_l, topk);
                return;
            case 256:
                if (use_r4) {
                    sybila_moe_fp8_k::moe_fp8_g2_reduce_mrow_kernel<256, 4, 0>
                        <<<dim3(num_tokens, hidden_size / 16), block, 0, stream>>>(
                            i_u16, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, n_sc_l, topk);
                } else {
                    sybila_moe_fp8_k::moe_fp8_g2_reduce_mrow_kernel<256, 2, 0>
                        <<<dim3(num_tokens, hidden_size / 8), block, 0, stream>>>(
                            i_u16, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, n_sc_l, topk);
                }
                return;
            case 512:
                if (use_r4) {
                    sybila_moe_fp8_k::moe_fp8_g2_reduce_mrow_kernel<512, 4, 0>
                        <<<dim3(num_tokens, hidden_size / 8), block, 0, stream>>>(
                            i_u16, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, n_sc_l, topk);
                } else {
                    sybila_moe_fp8_k::moe_fp8_g2_reduce_mrow_kernel<512, 2, 0>
                        <<<dim3(num_tokens, hidden_size / 4), block, 0, stream>>>(
                            i_u16, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, n_sc_l, topk);
                }
                return;
            default: break;
        }
    }

    sybila_moe_fp8_k::moe_fp8_g2_reduce_generic_kernel<<<dim3(num_tokens, hidden_size), dim3(64), 0, stream>>>(
        i_u16, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, inter_local, n_sc_l, topk);
}

void sybila_moe_fp8_grouped_g1_swiglu(
    const void*    x_bf16,
    const uint8_t* w13_fp8,
    const float*   s13_f32,
    const int32_t* sorted_slots,
    const int32_t* tile_exp_id,
    const int32_t* tile_start,
    const int32_t* tile_count,
    const int32_t* num_tiles_dev,
    int32_t        max_tiles,
    void*          inter_bf16,
    int32_t        hidden_size,
    int32_t        inter_local,
    int32_t        n_sc_l,
    int32_t        topk,
    hipStream_t    stream
) {
    if (max_tiles <= 0 || inter_local <= 0 || hidden_size <= 0 || n_sc_l <= 0 || topk <= 0 ||
        x_bf16 == nullptr || w13_fp8 == nullptr || s13_f32 == nullptr ||
        num_tiles_dev == nullptr || inter_bf16 == nullptr) return;
    if ((hidden_size & 127) != 0) return;
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x_bf16);
    uint16_t*       i_u16 = reinterpret_cast<uint16_t*>(inter_bf16);
    const dim3 grid(static_cast<unsigned>(max_tiles), static_cast<unsigned>((inter_local + 63) / 64));
    const dim3 block(256);

    if (max_tiles <= 320) {
        sybila_moe_fp8_k::moe_fp8_grouped_g1_16k_mfma_kernel<1><<<grid, block, 0, stream>>>(
            x_u16, w13_fp8, s13_f32, sorted_slots, tile_exp_id, tile_start, tile_count,
            num_tiles_dev, i_u16, hidden_size, inter_local, n_sc_l, topk);
    } else {
        sybila_moe_fp8_k::moe_fp8_grouped_g1_16k_mfma_kernel<0><<<grid, block, 0, stream>>>(
            x_u16, w13_fp8, s13_f32, sorted_slots, tile_exp_id, tile_start, tile_count,
            num_tiles_dev, i_u16, hidden_size, inter_local, n_sc_l, topk);
    }
}

// Grouped FP8 G2 + weighted atomicAdd: caller MUST hipMemsetAsync(out_f32, 0, ...)
// beforehand; num_tiles_dev[0] == 0 is a clean no-op (EP zero-match safe).
void sybila_moe_fp8_grouped_g2_reduce(
    const void*    inter_bf16,
    const uint8_t* w2_fp8,
    const float*   s2_f32,
    const int32_t* sorted_slots,
    const float*   topk_weights,
    const int32_t* tile_exp_id,
    const int32_t* tile_start,
    const int32_t* tile_count,
    const int32_t* num_tiles_dev,
    int32_t        max_tiles,
    float*         out_f32,
    int32_t        hidden_size,
    int32_t        inter_local,
    int32_t        n_sc_l,
    int32_t        topk,
    hipStream_t    stream
) {
    if (max_tiles <= 0 || inter_local <= 0 || hidden_size <= 0 || n_sc_l <= 0 || topk <= 0 ||
        inter_bf16 == nullptr || w2_fp8 == nullptr || s2_f32 == nullptr ||
        num_tiles_dev == nullptr || out_f32 == nullptr) return;
    const uint16_t* i_u16 = reinterpret_cast<const uint16_t*>(inter_bf16);
    const dim3 block(256);

    if ((hidden_size & 127) == 0 && (inter_local & 127) == 0) {
        if (max_tiles <= 512) {
            sybila_moe_fp8_k::moe_fp8_grouped_g2_k128_mfma_kernel<1, 2>
                <<<dim3(max_tiles, hidden_size / 128), block, 0, stream>>>(
                    i_u16, w2_fp8, s2_f32, sorted_slots, topk_weights,
                    tile_exp_id, tile_start, tile_count, num_tiles_dev,
                    out_f32, hidden_size, inter_local, n_sc_l, topk);
        } else if (max_tiles <= 1024) {
            sybila_moe_fp8_k::moe_fp8_grouped_g2_k128_mfma_kernel<0, 2>
                <<<dim3(max_tiles, hidden_size / 128), block, 0, stream>>>(
                    i_u16, w2_fp8, s2_f32, sorted_slots, topk_weights,
                    tile_exp_id, tile_start, tile_count, num_tiles_dev,
                    out_f32, hidden_size, inter_local, n_sc_l, topk);
        } else {
            sybila_moe_fp8_k::moe_fp8_grouped_g2_k128_mfma_kernel<0, 1>
                <<<dim3(max_tiles, hidden_size / 64), block, 0, stream>>>(
                    i_u16, w2_fp8, s2_f32, sorted_slots, topk_weights,
                    tile_exp_id, tile_start, tile_count, num_tiles_dev,
                    out_f32, hidden_size, inter_local, n_sc_l, topk);
        }
        return;
    }

    if ((hidden_size & 127) == 0 && inter_local == 64) {
        if (max_tiles <= 512) {
            sybila_moe_fp8_k::moe_fp8_grouped_g2_bk64_mfma_kernel<1>
                <<<dim3(max_tiles, hidden_size / 64), block, 0, stream>>>(
                    i_u16, w2_fp8, s2_f32, sorted_slots, topk_weights,
                    tile_exp_id, tile_start, tile_count, num_tiles_dev,
                    out_f32, hidden_size, n_sc_l, topk);
        } else {
            sybila_moe_fp8_k::moe_fp8_grouped_g2_bk64_mfma_kernel<0>
                <<<dim3(max_tiles, hidden_size / 64), block, 0, stream>>>(
                    i_u16, w2_fp8, s2_f32, sorted_slots, topk_weights,
                    tile_exp_id, tile_start, tile_count, num_tiles_dev,
                    out_f32, hidden_size, n_sc_l, topk);
        }
        return;
    }

    sybila_moe_fp8_k::moe_fp8_grouped_g2_generic_kernel
        <<<dim3(max_tiles, (hidden_size + 3) / 4), block, 0, stream>>>(
            i_u16, w2_fp8, s2_f32, sorted_slots, topk_weights,
            tile_exp_id, tile_start, tile_count, num_tiles_dev,
            out_f32, hidden_size, inter_local, n_sc_l, topk);
}


void sybila_shared_expert_gate_mul(
    const void* x_bf16,
    const void* gate_w_bf16,
    void*       shared_out_bf16,
    int32_t     num_tokens,
    int32_t     hidden_size,
    hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    if (hidden_size == 2048) {
        sybila_moe_fp8::shared_expert_gate_mul_2048_kernel<<<dim3(num_tokens), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_bf16),
            reinterpret_cast<const uint4*>(gate_w_bf16),
            reinterpret_cast<uint4*>(shared_out_bf16));
        return;
    }
    sybila_moe_fp8::shared_expert_gate_mul_generic_kernel<<<dim3(num_tokens), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x_bf16),
        reinterpret_cast<const uint16_t*>(gate_w_bf16),
        reinterpret_cast<uint16_t*>(shared_out_bf16),
        hidden_size);
}

void sybila_shared_expert_fused_bf16(
    const void* x_bf16,
    const void* shared_gu_bf16,
    const void* shared_dn_bf16,
    const void* shared_gate_bf16,
    void*       inter_scratch,
    void*       shared_out_bf16,
    int32_t     num_tokens,
    int32_t     hidden_size,
    int32_t     inter_local,
    hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || inter_local <= 0) return;

    if (hidden_size == 2048 && num_tokens <= 64) {
        const uint4* x_all_u4  = reinterpret_cast<const uint4*>(x_bf16);
        const uint4* gu_u4     = reinterpret_cast<const uint4*>(shared_gu_bf16);
        const uint4* dn_u4     = reinterpret_cast<const uint4*>(shared_dn_bf16);
        const uint4* gate_u4   = reinterpret_cast<const uint4*>(shared_gate_bf16);
        uint16_t*    inter_all = reinterpret_cast<uint16_t*>(inter_scratch);
        uint16_t*    out_all   = reinterpret_cast<uint16_t*>(shared_out_bf16);
        const dim3   grid1(static_cast<unsigned>(inter_local + 1));

        for (int32_t tok_off = 0; tok_off < num_tokens; tok_off += 8) {
            const int32_t chunk = (num_tokens - tok_off < 8) ? (num_tokens - tok_off) : 8;
            const uint4* x_u4    = x_all_u4 + int64_t(tok_off) * 256;
            uint16_t*    inter_c = inter_all + int64_t(tok_off) * inter_local;
            uint16_t*    out_c   = out_all + int64_t(tok_off) * 2048;

            switch (chunk) {
                case 1: sybila_moe_fp8::shared_gu_swiglu_plus_gate_2048_kernel<1><<<grid1, 256, 0, stream>>>(x_u4, gu_u4, gate_u4, inter_c, chunk, inter_local); break;
                case 2: sybila_moe_fp8::shared_gu_swiglu_plus_gate_2048_kernel<2><<<grid1, 256, 0, stream>>>(x_u4, gu_u4, gate_u4, inter_c, chunk, inter_local); break;
                case 3: sybila_moe_fp8::shared_gu_swiglu_plus_gate_2048_kernel<3><<<grid1, 256, 0, stream>>>(x_u4, gu_u4, gate_u4, inter_c, chunk, inter_local); break;
                case 4: sybila_moe_fp8::shared_gu_swiglu_plus_gate_2048_kernel<4><<<grid1, 256, 0, stream>>>(x_u4, gu_u4, gate_u4, inter_c, chunk, inter_local); break;
                default: sybila_moe_fp8::shared_gu_swiglu_plus_gate_2048_kernel<0><<<grid1, 256, 0, stream>>>(x_u4, gu_u4, gate_u4, inter_c, chunk, inter_local); break;
            }

            const uint4* inter_u4 = reinterpret_cast<const uint4*>(inter_c);
            switch (inter_local) {
                case 64:  sybila_moe_fp8::launch_shared_dn_scaled_2048<64>(inter_u4, dn_u4, out_c, chunk, stream); break;
                case 128: sybila_moe_fp8::launch_shared_dn_scaled_2048<128>(inter_u4, dn_u4, out_c, chunk, stream); break;
                case 256: sybila_moe_fp8::launch_shared_dn_scaled_2048<256>(inter_u4, dn_u4, out_c, chunk, stream); break;
                case 512: sybila_moe_fp8::launch_shared_dn_scaled_2048<512>(inter_u4, dn_u4, out_c, chunk, stream); break;
                default:
                    sybila_moe_fp8::shared_dn_scaled_generic_kernel<<<dim3(2048), 64, 0, stream>>>(
                        inter_c, reinterpret_cast<const uint16_t*>(shared_dn_bf16),
                        out_c, chunk, 2048, inter_local);
                    break;
            }
        }
        return;
    }

    // Generic fallback for any hidden_size != 2048: fused gate+up+SwiGLU -> down_proj -> gate_mul
    sybila_moe_fp8::shared_gu_swiglu_generic_kernel<<<dim3(num_tokens, inter_local), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x_bf16),
        reinterpret_cast<const uint16_t*>(shared_gu_bf16),
        reinterpret_cast<uint16_t*>(inter_scratch),
        num_tokens, hidden_size, inter_local);
    sybila_gemm_bf16_small_m(
        inter_scratch, shared_dn_bf16, shared_out_bf16,
        num_tokens, hidden_size, inter_local, 0, 1, stream);
    cdna::sybila_shared_expert_gate_mul(
        x_bf16, shared_gate_bf16, shared_out_bf16, num_tokens, hidden_size, stream);
}

} // namespace sybila::kernels::cdna

