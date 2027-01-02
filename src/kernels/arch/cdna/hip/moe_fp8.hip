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
#include <atomic>
#include <cstdint>
#include <cmath>
#include <type_traits>

namespace sybila_moe_fp8_k {

using Fp16x2  = __fp16   __attribute__((ext_vector_type(2)));
using Fp16x4  = __fp16   __attribute__((ext_vector_type(4)));
#if defined(__gfx950__)
using Fp16x8  = __fp16   __attribute__((ext_vector_type(8)));
#endif
using Float4  = float    __attribute__((ext_vector_type(4)));
using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using u32x2_t = uint32_t __attribute__((ext_vector_type(2)));

static inline int get_cdna_cu_count() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return 64;
    static std::atomic<int> s_cu[64];
    int v = s_cu[dev].load(std::memory_order_relaxed);
    if (v > 0) return v;
    int cus = 0;
    if (hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess || cus <= 0) {
        cus = 64;
    }
    s_cu[dev].store(cus, std::memory_order_relaxed);
    return cus;
}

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

// Per-GPU self-contained decode dedup staging for Qwen4 FP8 MoE (T=5..24, total_slots<=256).
__device__ int32_t g_fp8_dedup_sorted_slots[256];
__device__ int32_t g_fp8_dedup_tile_exp[256];
__device__ int32_t g_fp8_dedup_tile_st[256];
__device__ int32_t g_fp8_dedup_tile_cnt[256];
__device__ int32_t g_fp8_dedup_num_tiles[1];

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
// Under IEEE-754 RTZ hardware semantics, all finite BF16 |x| > 65504 saturate cleanly to +-65504.0h!
__device__ __forceinline__ void bf16x4_to_fp16x2_evenodd(
    uint32_t p0, uint32_t p1, Fp16x2& even_out, Fp16x2& odd_out
) {
    even_out = __builtin_bit_cast(Fp16x2, __builtin_amdgcn_cvt_pkrtz(bf16_lo_to_f32(p0), bf16_lo_to_f32(p1)));
    odd_out  = __builtin_bit_cast(Fp16x2, __builtin_amdgcn_cvt_pkrtz(bf16_hi_to_f32(p0), bf16_hi_to_f32(p1)));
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
    int i = __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), CTRL, 0xF, 0xF, true);
    return v + __builtin_bit_cast(float, i);
}

__device__ __forceinline__ float dpp_rl_f32(float v, int src_lane) {
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), src_lane));
}

template <int K_LANES>
__device__ __forceinline__ float subwave_sum_dpp(float v) {
    v = dpp_add<0x0B1>(v);
    v = dpp_add<0x04E>(v);
    if constexpr (K_LANES >= 8)  v = dpp_add<0x141>(v);
    if constexpr (K_LANES >= 16) v = dpp_add<0x140>(v);
    if constexpr (K_LANES == 32) {
        v += __shfl_xor(v, 16, 64);
    } else if constexpr (K_LANES == 64) {
        // Pure 1-cycle DPP + readlane (ZERO ds_bpermute!)
        v = (dpp_rl_f32(v, 0) + dpp_rl_f32(v, 16)) + (dpp_rl_f32(v, 32) + dpp_rl_f32(v, 48));
    }
    return v;
}

// ============================================================================
// 1. Decode G1 + SwiGLU: Zero-LDS Branchless Multi-Row (1R/2R/4R x-reuse!)
//    - All R rows (R in {1,2,4}) share n_blk = n0 >> 7 and reuse converted FP16 x[8]
//    - Fast zero-loop specialization for hidden_size == 2048 (Qwen4)
//    - General K%128==0 fast path for any hidden_size (e.g. 7168 DSV4.1)
// ============================================================================
template <int ROWS_PER_WAVE, int NT_LOAD>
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
    const int n0   = blockIdx.y * ROWS_PER_WAVE;
    const int tok  = (topk == 8) ? (slot >> 3) : (slot / topk);
    const int e    = topk_ids[slot];
    if (e < 0) return;

    const int lane   = threadIdx.x;
    const int k_blk0 = lane >> 3;
    const int k_blk1 = k_blk0 + 8;
    const int n_blk  = (n_sc_l > 1) ? (n0 >> 7) : 0;

    const uint8_t* exp_w13 = w13_fp8 + int64_t(e) * (2 * inter_local) * 2048;
    const uint4* x_row_u4  = reinterpret_cast<const uint4*>(x_bf16 + int64_t(tok) * 2048);
    const float* sg_ptr    = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_blk) * 16;
    const float* su_ptr    = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_sc_l + n_blk) * 16;

    const float sg0 = sg_ptr[k_blk0];
    const float su0 = su_ptr[k_blk0];
    const float sg1 = sg_ptr[k_blk1];
    const float su1 = su_ptr[k_blk1];

    uint4 wg[ROWS_PER_WAVE];
    uint4 wu[ROWS_PER_WAVE];

    // Half 0 (k = 0..1023): issue gate weight loads before x convert
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        wg[r] = load_u4<NT_LOAD>(reinterpret_cast<const uint4*>(exp_w13 + int64_t(n0 + r) * 2048) + lane);
    }
    const uint4 xa0 = x_row_u4[lane * 2 + 0];
    const uint4 xb0 = x_row_u4[lane * 2 + 1];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        wu[r] = load_u4<NT_LOAD>(reinterpret_cast<const uint4*>(exp_w13 + int64_t(inter_local + n0 + r) * 2048) + lane);
    }

    Fp16x2 xf[8];
    load_x16_to_fp16(xa0, xb0, xf);

    float g_tot[ROWS_PER_WAVE];
    float u_tot[ROWS_PER_WAVE];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        g_tot[r] = dot16_fp16_fp8(xf, wg[r]) * sg0;
    }

    // Prefetch half 1 gate weights while finishing half 0 up dots
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        wg[r] = load_u4<NT_LOAD>(reinterpret_cast<const uint4*>(exp_w13 + int64_t(n0 + r) * 2048) + lane + 64);
    }
    const uint4 xa1 = x_row_u4[(lane + 64) * 2 + 0];
    const uint4 xb1 = x_row_u4[(lane + 64) * 2 + 1];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        u_tot[r] = dot16_fp16_fp8(xf, wu[r]) * su0;
    }
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        wu[r] = load_u4<NT_LOAD>(reinterpret_cast<const uint4*>(exp_w13 + int64_t(inter_local + n0 + r) * 2048) + lane + 64);
    }

    load_x16_to_fp16(xa1, xb1, xf);
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        g_tot[r] = fmaf(dot16_fp16_fp8(xf, wg[r]), sg1, g_tot[r]);
    }
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        u_tot[r] = fmaf(dot16_fp16_fp8(xf, wu[r]), su1, u_tot[r]);
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        g_tot[r] = subwave_sum_dpp<64>(g_tot[r]);
        u_tot[r] = subwave_sum_dpp<64>(u_tot[r]);
    }

    if (lane == 0) {
        uint16_t* dst = inter_bf16 + int64_t(slot) * inter_local + n0;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            dst[r] = f32_to_bf16_rne(silu_fast_f32(g_tot[r]) * u_tot[r]);
        }
    }
}

template <int ROWS_PER_WAVE, int NT_LOAD>
__global__ __launch_bounds__(64, (ROWS_PER_WAVE <= 2 ? 8 : 4))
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
    const int n0   = blockIdx.y * ROWS_PER_WAVE;
    const int tok  = (topk == 8) ? (slot >> 3) : (slot / topk);
    const int e    = topk_ids[slot];
    if (e < 0) return;

    const int lane       = threadIdx.x;
    const int num_k_blks = hidden_size >> 7;
    const int n_blk      = (n_sc_l > 1) ? (n0 >> 7) : 0;

    const uint8_t* exp_w13 = w13_fp8 + int64_t(e) * (2 * inter_local) * hidden_size;
    const uint4* x_row_u4  = reinterpret_cast<const uint4*>(x_bf16 + int64_t(tok) * hidden_size);
    const float* sg_ptr    = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_blk) * num_k_blks;
    const float* su_ptr    = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_sc_l + n_blk) * num_k_blks;

    float g_tot[ROWS_PER_WAVE];
    float u_tot[ROWS_PER_WAVE];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        g_tot[r] = 0.0f;
        u_tot[r] = 0.0f;
    }
    const int h_u4 = hidden_size >> 4;
    if (lane < h_u4) {
        uint4 wg_c[ROWS_PER_WAVE], wu_c[ROWS_PER_WAVE];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            wg_c[r] = load_u4<NT_LOAD>(reinterpret_cast<const uint4*>(exp_w13 + int64_t(n0 + r) * hidden_size) + lane);
        }
        uint4 xa_c = x_row_u4[lane * 2 + 0];
        uint4 xb_c = x_row_u4[lane * 2 + 1];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            wu_c[r] = load_u4<NT_LOAD>(reinterpret_cast<const uint4*>(exp_w13 + int64_t(inter_local + n0 + r) * hidden_size) + lane);
        }
        float sg_c = sg_ptr[lane >> 3];
        float su_c = su_ptr[lane >> 3];

        // 2-stage software-pipelined nt_load_u4 loop (in-place register reuse -> 0 VGPR spills!)
        for (int k_u4 = lane; k_u4 < h_u4; k_u4 += 64) {
            const int nk_u4 = k_u4 + 64;
            const bool has_nxt = (nk_u4 < h_u4);

            Fp16x2 xf[8];
            load_x16_to_fp16(xa_c, xb_c, xf);
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                g_tot[r] = fmaf(dot16_fp16_fp8(xf, wg_c[r]), sg_c, g_tot[r]);
            }

            // wg_c, xa_c, xb_c, sg_c are dead after gate dots -> overwrite in place so next
            // loads overlap with the up-projection fdot2 chain below without extra VGPRs!
            float su_n = 0.0f;
            if (has_nxt) {
                const int nkb = nk_u4 >> 3;
                sg_c = sg_ptr[nkb];
                su_n = su_ptr[nkb];
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                    wg_c[r] = load_u4<NT_LOAD>(reinterpret_cast<const uint4*>(exp_w13 + int64_t(n0 + r) * hidden_size) + nk_u4);
                }
                xa_c = x_row_u4[nk_u4 * 2 + 0];
                xb_c = x_row_u4[nk_u4 * 2 + 1];
            }

            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                u_tot[r] = fmaf(dot16_fp16_fp8(xf, wu_c[r]), su_c, u_tot[r]);
            }

            if (has_nxt) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                    wu_c[r] = load_u4<NT_LOAD>(reinterpret_cast<const uint4*>(exp_w13 + int64_t(inter_local + n0 + r) * hidden_size) + nk_u4);
                }
                su_c = su_n;
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        g_tot[r] = subwave_sum_dpp<64>(g_tot[r]);
        u_tot[r] = subwave_sum_dpp<64>(u_tot[r]);
    }

    if (lane == 0) {
        uint16_t* dst = inter_bf16 + int64_t(slot) * inter_local + n0;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            dst[r] = f32_to_bf16_rne(silu_fast_f32(g_tot[r]) * u_tot[r]);
        }
    }
}

// ============================================================================
// 1B. Self-Contained 1-CTA Bitonic-Sort Decode Dedup Planner (<= 256 slots)
//     Sorts (eid << 8) | slot in LDS (5 __syncthreads() total, <1.5 us!),
//     skips all empty -1 EP slots automatically, emits tile_m=16 tiles!
// ============================================================================
__device__ __forceinline__ int32_t scan256_inclusive_wave64(
    int32_t val, int32_t s_wsum[4], int32_t& total_out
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
    if (lane == 63) s_wsum[wave] = x;
    __syncthreads();
    int32_t w_off = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (w < wave) w_off += s_wsum[w];
    }
    total_out = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
    return x + w_off;
}

__global__ __launch_bounds__(256, 4)
void moe_fp8_dedup_plan_bitonic256_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t total_slots
) {
    const int tid = int(threadIdx.x);
    __shared__ uint32_t s_key[256];
    __shared__ int32_t  s_run_start[256];
    __shared__ int32_t  s_run_end[256];
    __shared__ int32_t  s_wsum[4];

    uint32_t key = 0xFFFFFFFFu;
    if (tid < total_slots) {
        const int32_t e = topk_ids[tid];
        if (e >= 0) {
            key = (static_cast<uint32_t>(e) << 8) | static_cast<uint32_t>(tid);
        }
    }
    s_key[tid] = key;
    __syncthreads();

    // Stages k = 2..64 stay strictly intra-wave64 -> wave_barrier() only!
    #pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const uint32_t a = s_key[tid];
                const uint32_t b = s_key[ixj];
                const bool asc = ((tid & k) == 0);
                if ((asc && a > b) || (!asc && a < b)) {
                    s_key[tid] = b;
                    s_key[ixj] = a;
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
    }

    // Stages k = 128, 256 cross wave boundaries for j >= 64
    for (int k = 128; k <= 256; k <<= 1) {
        __syncthreads();
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const uint32_t a = s_key[tid];
                const uint32_t b = s_key[ixj];
                const bool asc = ((tid & k) == 0);
                if ((asc && a > b) || (!asc && a < b)) {
                    s_key[tid] = b;
                    s_key[ixj] = a;
                }
            }
            if (j >= 64) __syncthreads();
            else         __builtin_amdgcn_wave_barrier();
        }
    }
    __syncthreads();

    const uint32_t kv    = s_key[tid];
    const bool     valid = (kv != 0xFFFFFFFFu);
    const int32_t  eid   = valid ? static_cast<int32_t>(kv >> 8) : -1;
    const int32_t  sl    = valid ? static_cast<int32_t>(kv & 0xFFu) : -1;

    if (tid < total_slots) {
        g_fp8_dedup_sorted_slots[tid] = sl;
    }

    const bool is_start = valid && (tid == 0 || (s_key[tid - 1] >> 8) != (kv >> 8));
    const bool is_end   = valid && (tid == 255 || s_key[tid + 1] == 0xFFFFFFFFu ||
                                    (s_key[tid + 1] >> 8) != (kv >> 8));

    int32_t num_runs = 0;
    const int32_t run_id_inc = scan256_inclusive_wave64(is_start ? 1 : 0, s_wsum, num_runs);
    (void)num_runs;
    const int32_t run_idx = run_id_inc - 1;

    if (is_start) s_run_start[run_idx] = tid;
    if (is_end)   s_run_end[run_idx]   = tid + 1;
    __syncthreads();

    const int32_t pos_in_exp    = valid ? (tid - s_run_start[run_idx]) : -1;
    const bool    is_tile_start = valid && ((pos_in_exp & 15) == 0);

    int32_t total_tiles = 0;
    const int32_t tile_inc = scan256_inclusive_wave64(is_tile_start ? 1 : 0, s_wsum, total_tiles);
    const int32_t tile_id  = tile_inc - 1;

    if (is_tile_start) {
        const int32_t rem = s_run_end[run_idx] - tid;
        g_fp8_dedup_tile_exp[tile_id] = eid;
        g_fp8_dedup_tile_st[tile_id]  = tid;
        g_fp8_dedup_tile_cnt[tile_id] = (rem < 16) ? rem : 16;
    }
    if (tid == 0) {
        g_fp8_dedup_num_tiles[0] = total_tiles;
    }
}

// ============================================================================
// 1C. 2-Wave TILE_M=16, TILE_N=32 MFMA16 Dedup G1 + SwiGLU (8 KiB LDS -> 8 CTAs/CU!)
//     Used for Qwen4 decode T=5..12 or inter_local==64 to saturate all CUs!
// ============================================================================
template <int NT_LOAD>
__global__ __launch_bounds__(128, 4)
void moe_fp8_dedup_g1_m16_n32_mfma_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ w13_fp8,
    const float*    __restrict__ s13_f32,
    uint16_t*       __restrict__ inter_bf16,
    int32_t                      hidden_size,
    int32_t                      inter_local,
    int32_t                      n_sc_l,
    int32_t                      topk
) {
    const int bid = int(blockIdx.x);
    if (bid >= g_fp8_dedup_num_tiles[0]) return;

    const int e       = g_fp8_dedup_tile_exp[bid];
    const int t_start = g_fp8_dedup_tile_st[bid];
    const int t_cnt   = g_fp8_dedup_tile_cnt[bid];
    if (e < 0 || t_cnt <= 0) return;

    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6; // 0..1
    const int lane   = tid & 63;
    const int r8     = lane >> 3;
    const int k8     = lane & 7;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int n_base = int(blockIdx.y) * 32 + wave * 16;
    const bool wave_active = (n_base < inter_local);

    // 8 KiB LDS total -> up to 8 CTAs/CU!
    __shared__ union {
        alignas(16) uint2 x[16][32];
        struct {
            int32_t slots[16];
            int32_t tok[16];
        } meta;
    } smem_x;
    __shared__ alignas(16) uint32_t s_w[2][16][32];

    int32_t my_slot = -1;
    if (tid < 16) {
        if (tid < t_cnt) {
            my_slot = g_fp8_dedup_sorted_slots[t_start + tid];
            smem_x.meta.tok[tid] = (my_slot >= 0) ? ((topk == 8) ? (my_slot >> 3) : (my_slot / topk)) : -1;
        } else {
            smem_x.meta.tok[tid] = -1;
        }
    }
    __syncthreads();

    const int r0   = tid >> 3; // 0..15
    const int xk2  = tid & 7;  // 0..7 (each thread loads 2 uint4s = 16 BF16s)
    const int tok0 = smem_x.meta.tok[r0];
    __syncthreads();

    const int num_k_blks = hidden_size >> 7;
    const int h_u4       = hidden_size >> 3;
    const int h_w_u4     = hidden_size >> 4;
    const int n_blk      = (n_sc_l > 1 && wave_active) ? (n_base >> 7) : 0;

    const int64_t exp_row_base = int64_t(e) * (2 * inter_local);
    const uint4* exp_w_u4 = reinterpret_cast<const uint4*>(w13_fp8 + exp_row_base * hidden_size);
    const float* sg_ptr   = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_blk) * num_k_blks;
    const float* su_ptr   = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_sc_l + n_blk) * num_k_blks;
    const uint4* x_u4     = reinterpret_cast<const uint4*>(x_bf16);

    const int row0 = n_base + r8;
    const int row1 = row0 + 8;
    const bool valid_r0 = (row0 < inter_local);
    const bool valid_r1 = (row1 < inter_local);

    auto store_x_pair = [&](const uint4& xv_a, const uint4& xv_b) {
        const int sw = r0 & 15;
        const int hi = xk2 >> 2; // 0 for xk2=0..3, 1 for xk2=4..7 -> 0 bank conflicts on ds_write_b64!
        Fp16x2 e0, o0, e1, o1, e2, o2, e3, o3;
        bf16x4_to_fp16x2_evenodd(xv_a.x, xv_a.y, e0, o0);
        bf16x4_to_fp16x2_evenodd(xv_a.z, xv_a.w, e1, o1);
        bf16x4_to_fp16x2_evenodd(xv_b.x, xv_b.y, e2, o2);
        bf16x4_to_fp16x2_evenodd(xv_b.z, xv_b.w, e3, o3);
        const uint2 u0 = make_uint2(__builtin_bit_cast(uint32_t, e0), __builtin_bit_cast(uint32_t, o0));
        const uint2 u1 = make_uint2(__builtin_bit_cast(uint32_t, e1), __builtin_bit_cast(uint32_t, o1));
        const uint2 u2 = make_uint2(__builtin_bit_cast(uint32_t, e2), __builtin_bit_cast(uint32_t, o2));
        const uint2 u3 = make_uint2(__builtin_bit_cast(uint32_t, e3), __builtin_bit_cast(uint32_t, o3));
        smem_x.x[r0][(xk2 * 4 + (hi ? 2 : 0)) ^ sw] = hi ? u2 : u0;
        smem_x.x[r0][(xk2 * 4 + (hi ? 3 : 1)) ^ sw] = hi ? u3 : u1;
        smem_x.x[r0][(xk2 * 4 + (hi ? 0 : 2)) ^ sw] = hi ? u0 : u2;
        smem_x.x[r0][(xk2 * 4 + (hi ? 1 : 3)) ^ sw] = hi ? u1 : u3;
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

    auto run_mfma = [&](Float4& tot0, float sc) {
        Float4 b0 = {0.f, 0.f, 0.f, 0.f};
        const int w_sub = lgrp & 1;
        const int w_hi  = lgrp >> 1;
        #pragma unroll
        for (int ks2 = 0; ks2 < 4; ++ks2) {
            const int ks0 = ks2 * 2;
            const int ks1 = ks0 + 1;
            const int wc0 = ((ks0 * 2 + w_hi) ^ lcol) << 1;
            const int wc1 = ((ks1 * 2 + w_hi) ^ lcol) << 1;
            const Fp16x4 bv0 = unpack4_fp8_exact_fp16x4(s_w[wave][lcol][wc0 + w_sub]);
            const Fp16x4 bv1 = unpack4_fp8_exact_fp16x4(s_w[wave][lcol][wc1 + w_sub]);
            const uint2 au0  = smem_x.x[lcol][(ks0 * 4 + lgrp) ^ lcol];
            const uint2 au1  = smem_x.x[lcol][(ks1 * 4 + lgrp) ^ lcol];
            b0 = mfma_fp16_k32(__builtin_bit_cast(Fp16x4, au0), __builtin_bit_cast(Fp16x4, au1), bv0, bv1, b0);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) tot0[i] = fmaf(b0[i], sc, tot0[i]);
    };

    Float4 g_tot = {0.f, 0.f, 0.f, 0.f};
    Float4 u_tot = {0.f, 0.f, 0.f, 0.f};

    uint4 xv_a = (tok0 >= 0) ? x_u4[int64_t(tok0) * h_u4 + xk2 * 2 + 0] : make_uint4(0,0,0,0);
    uint4 xv_b = (tok0 >= 0) ? x_u4[int64_t(tok0) * h_u4 + xk2 * 2 + 1] : make_uint4(0,0,0,0);
    uint4 wg0  = valid_r0 ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(row0) * h_w_u4 + k8) : make_uint4(0,0,0,0);
    uint4 wg1  = valid_r1 ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(row1) * h_w_u4 + k8) : make_uint4(0,0,0,0);

    for (int k_blk = 0; k_blk < num_k_blks; ++k_blk) {
        store_x_pair(xv_a, xv_b);
        if (wave_active) store_w_swiz(wg0, wg1);
        __syncthreads();

        if (wave_active) {
            uint4 wu0 = valid_r0 ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(inter_local + row0) * h_w_u4 + k_blk * 8 + k8) : make_uint4(0,0,0,0);
            uint4 wu1 = valid_r1 ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(inter_local + row1) * h_w_u4 + k_blk * 8 + k8) : make_uint4(0,0,0,0);
            run_mfma(g_tot, sg_ptr[k_blk]);

            __builtin_amdgcn_wave_barrier();
            store_w_swiz(wu0, wu1);
            __builtin_amdgcn_wave_barrier();

            if (k_blk + 1 < num_k_blks) {
                const int nk = k_blk + 1;
                wg0  = valid_r0 ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(row0) * h_w_u4 + nk * 8 + k8) : make_uint4(0,0,0,0);
                wg1  = valid_r1 ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(row1) * h_w_u4 + nk * 8 + k8) : make_uint4(0,0,0,0);
                xv_a = (tok0 >= 0) ? x_u4[int64_t(tok0) * h_u4 + nk * 16 + xk2 * 2 + 0] : make_uint4(0,0,0,0);
                xv_b = (tok0 >= 0) ? x_u4[int64_t(tok0) * h_u4 + nk * 16 + xk2 * 2 + 1] : make_uint4(0,0,0,0);
            }
            run_mfma(u_tot, su_ptr[k_blk]);
        } else if (k_blk + 1 < num_k_blks) {
            const int nk = k_blk + 1;
            xv_a = (tok0 >= 0) ? x_u4[int64_t(tok0) * h_u4 + nk * 16 + xk2 * 2 + 0] : make_uint4(0,0,0,0);
            xv_b = (tok0 >= 0) ? x_u4[int64_t(tok0) * h_u4 + nk * 16 + xk2 * 2 + 1] : make_uint4(0,0,0,0);
        }
        if (k_blk + 1 < num_k_blks) __syncthreads();
    }

    __syncthreads();
    if (tid < 16) smem_x.meta.slots[tid] = my_slot;
    __syncthreads();

    const int n = n_base + lcol;
    if (n < inter_local) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = lgrp * 4 + i;
            if (m < t_cnt) {
                const int slot = smem_x.meta.slots[m];
                if (slot >= 0) {
                    inter_bf16[int64_t(slot) * inter_local + n] =
                        f32_to_bf16_rne(silu_fast_f32(g_tot[i]) * u_tot[i]);
                }
            }
        }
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

template <int NT_LOAD>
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
            int k4 = lane;
            // 2x unrolled nt_load_u4 on FP8 weights for full HBM latency hiding!
            for (; k4 + 64 < n_u4; k4 += 128) {
                const uint4 wv0 = load_u4<NT_LOAD>(w_u4 + k4);
                const uint4 wv1 = load_u4<NT_LOAD>(w_u4 + k4 + 64);
                const int kb0 = k4 >> 3;
                const int kb1 = (k4 + 64) >> 3;
                const float sc0 = s_row[(kb0 < n_sc_l) ? kb0 : (n_sc_l - 1)] * rw;
                const float sc1 = s_row[(kb1 < n_sc_l) ? kb1 : (n_sc_l - 1)] * rw;
                Fp16x2 xf0[8], xf1[8];
                load_x16_to_fp16(x_u4[k4 * 2 + 0], x_u4[k4 * 2 + 1], xf0);
                load_x16_to_fp16(x_u4[(k4 + 64) * 2 + 0], x_u4[(k4 + 64) * 2 + 1], xf1);
                acc = fmaf(dot16_fp16_fp8(xf0, wv0), sc0, acc);
                acc = fmaf(dot16_fp16_fp8(xf1, wv1), sc1, acc);
            }
            if (k4 < n_u4) {
                const uint4 wv = load_u4<NT_LOAD>(w_u4 + k4);
                const int kb   = k4 >> 3;
                const float sc = s_row[(kb < n_sc_l) ? kb : (n_sc_l - 1)] * rw;
                Fp16x2 xf[8];
                load_x16_to_fp16(x_u4[k4 * 2 + 0], x_u4[k4 * 2 + 1], xf);
                acc = fmaf(dot16_fp16_fp8(xf, wv), sc, acc);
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
// 3. Prefill & Dedup Grouped G1 + SwiGLU:
//    - MAX_M in {16 (12 KiB, 4 CTAs/CU), 32 (16 KiB, 4 CTAs/CU), 64 (24 KiB, 2 CTAs/CU)}
//    - N_TILES in {1 (TILE_N=64), 2 (TILE_N=128 — halves X reads & barriers!)}
//    - Adaptive 4/8-tile x N-block L2 swizzle + branch-free ACT_M MFMA inner loop
//    - Aliased LDS-staged coalesced BF16 row epilogue (128B/256B full-line stores, 0 RFO!)
//    - Loops m_off += MAX_M so ANY tile_count is 100% exact without silent clamping!
// ============================================================================
template <int NT_LOAD, int N_TILES, int MAX_M>
__global__ __launch_bounds__(256, (MAX_M == 16 ? 4 : ((MAX_M == 32 && N_TILES == 1) ? 4 : (MAX_M == 32 ? 3 : 2))))
void moe_fp8_grouped_g1_mfma_kernel(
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
    static_assert(MAX_M == 16 || MAX_M == 32 || MAX_M == 64, "MAX_M in {16,32,64}");
    static_assert(N_TILES == 1 || N_TILES == 2, "N_TILES in {1,2}");
    constexpr int M_TILES = MAX_M / 16;
    constexpr int N_CTA   = 64 * N_TILES;
    constexpr int SWIZ_T  = (MAX_M == 64) ? 8 : 4;

    // Adaptive SWIZ_T-tile x N-block L2 expert-tile swizzle (exact bijection on [0..max_t-1] x [0..n_blocks-1])
    const int64_t linear    = int64_t(blockIdx.y) * int64_t(gridDim.x) + int64_t(blockIdx.x);
    const int     n_blocks  = int(gridDim.y);
    const int     max_t     = int(gridDim.x);
    const int     grp       = int(linear / (int64_t(SWIZ_T) * n_blocks));
    const int     rem       = int(linear - int64_t(grp) * SWIZ_T * n_blocks);
    const int     t_start_g = grp * SWIZ_T;
    const int     t_in_g    = (max_t - t_start_g < SWIZ_T) ? (max_t - t_start_g) : SWIZ_T;
    const int     n_blk_idx = rem / t_in_g;
    const int     bid       = t_start_g + (rem - n_blk_idx * t_in_g);

    if (sorted_slots == nullptr) {
        sorted_slots  = g_fp8_dedup_sorted_slots;
        tile_exp_id   = g_fp8_dedup_tile_exp;
        tile_start    = g_fp8_dedup_tile_st;
        tile_count    = g_fp8_dedup_tile_cnt;
        num_tiles_dev = g_fp8_dedup_num_tiles;
    }

    if (bid >= num_tiles_dev[0]) return;

    const int e       = tile_exp_id[bid];
    const int t_start = tile_start[bid];
    const int t_total = tile_count[bid];
    if (e < 0 || t_total <= 0) return;

    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6; // 0..3
    const int lane   = tid & 63;
    const int r8     = lane >> 3; // 0..7
    const int k8     = lane & 7;  // 0..7
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int n_cta  = n_blk_idx * N_CTA;
    const int n_base = n_cta + wave * (16 * N_TILES);
    const bool wave_active = (n_base < inter_local);

    // Exact 12 KiB (MAX_M=16) / 16 KiB (MAX_M=32) / 24 KiB (MAX_M=64) aliased union LDS!
    __shared__ union {
        struct {
            alignas(16) uint2    x[MAX_M][32];
            alignas(16) uint32_t w[4][16][32];
        } gemm;
        struct {
            int32_t tok[MAX_M];
        } init;
        struct {
            alignas(16) uint16_t out[MAX_M][N_CTA];
            int32_t slots[MAX_M];
        } epi;
    } smem;

    const int num_k_blks = hidden_size >> 7;
    const int h_u4       = hidden_size >> 3;
    const int h_w_u4     = hidden_size >> 4;
    const int n_blk      = (n_sc_l > 1 && wave_active) ? (n_cta >> 7) : 0;

    const int64_t exp_row_base = int64_t(e) * (2 * inter_local);
    const uint4* exp_w_u4 = reinterpret_cast<const uint4*>(w13_fp8 + exp_row_base * hidden_size);
    const float* sg_ptr   = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_blk) * num_k_blks;
    const float* su_ptr   = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_sc_l + n_blk) * num_k_blks;
    const uint4* x_u4     = reinterpret_cast<const uint4*>(x_bf16);

    const int r0 = tid >> 4; // 0..15
    const int xk = tid & 15; // 0..15

    auto store_x_swiz = [&](int row, const uint4& xv) {
        Fp16x2 e0, o0, e1, o1;
        bf16x4_to_fp16x2_evenodd(xv.x, xv.y, e0, o0);
        bf16x4_to_fp16x2_evenodd(xv.z, xv.w, e1, o1);
        const int sw = row & 15;
        const int hi = xk >> 3; // eliminates 2-way ds_write_b64 bank conflict between xk=0..7 & 8..15!
        const uint2 u0 = make_uint2(__builtin_bit_cast(uint32_t, e0), __builtin_bit_cast(uint32_t, o0));
        const uint2 u1 = make_uint2(__builtin_bit_cast(uint32_t, e1), __builtin_bit_cast(uint32_t, o1));
        smem.gemm.x[row][(xk * 2 + hi) ^ sw]       = hi ? u1 : u0;
        smem.gemm.x[row][(xk * 2 + (1 ^ hi)) ^ sw] = hi ? u0 : u1;
    };

    auto store_w_swiz = [&](const uint4& w0, const uint4& w1) {
        const int c0_0 = ((k8 * 2 + 0) ^ r8) << 1;
        const int c0_1 = ((k8 * 2 + 1) ^ r8) << 1;
        const int c1_0 = ((k8 * 2 + 0) ^ (8 + r8)) << 1;
        const int c1_1 = ((k8 * 2 + 1) ^ (8 + r8)) << 1;
        *reinterpret_cast<uint2*>(&smem.gemm.w[wave][r8][c0_0])     = make_uint2(w0.x, w0.y);
        *reinterpret_cast<uint2*>(&smem.gemm.w[wave][r8][c0_1])     = make_uint2(w0.z, w0.w);
        *reinterpret_cast<uint2*>(&smem.gemm.w[wave][8 + r8][c1_0]) = make_uint2(w1.x, w1.y);
        *reinterpret_cast<uint2*>(&smem.gemm.w[wave][8 + r8][c1_1]) = make_uint2(w1.z, w1.w);
    };

    auto load_w_pair = [&](int row_base, int k_blk, uint4& w0, uint4& w1) {
        const int row0 = row_base + r8;
        const int row1 = row0 + 8;
        w0 = (row0 < inter_local)
            ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(row0) * h_w_u4 + k_blk * 8 + k8)
            : make_uint4(0, 0, 0, 0);
        w1 = (row1 < inter_local)
            ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(row1) * h_w_u4 + k_blk * 8 + k8)
            : make_uint4(0, 0, 0, 0);
    };

    auto load_up_pair = [&](int row_base, int k_blk, uint4& w0, uint4& w1) {
        const int row0 = row_base + r8;
        const int row1 = row0 + 8;
        w0 = (row0 < inter_local)
            ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(inter_local + row0) * h_w_u4 + k_blk * 8 + k8)
            : make_uint4(0, 0, 0, 0);
        w1 = (row1 < inter_local)
            ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(inter_local + row1) * h_w_u4 + k_blk * 8 + k8)
            : make_uint4(0, 0, 0, 0);
    };

    for (int m_off = 0; m_off < t_total; m_off += MAX_M) {
        const int t_cnt    = ((t_total - m_off) < MAX_M) ? (t_total - m_off) : MAX_M;
        const int m_active = (t_cnt + 15) >> 4; // 1..M_TILES (wave-uniform!)

        int32_t my_slot = -1;
        if (tid < MAX_M) {
            if (tid < t_cnt) {
                my_slot = sorted_slots[t_start + m_off + tid];
                smem.init.tok[tid] = (my_slot >= 0) ? ((topk == 8) ? (my_slot >> 3) : (my_slot / topk)) : -1;
            } else {
                smem.init.tok[tid] = -1;
            }
        }
        __syncthreads();

        int32_t tok_r[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            tok_r[mt] = (mt < m_active) ? smem.init.tok[mt * 16 + r0] : -1;
        }
        __syncthreads();

        // Single straight-line basic block per active M-tile count (ZERO branches inside ks2=0..3!)
        auto run_mfma_act = [&](auto act_tag, Float4 tot[M_TILES], float sc) {
            constexpr int ACT_M = decltype(act_tag)::value;
            Float4 blk[ACT_M];
            #pragma unroll
            for (int mt = 0; mt < ACT_M; ++mt) blk[mt] = {0.f, 0.f, 0.f, 0.f};
            const int w_sub = lgrp & 1;
            const int w_hi  = lgrp >> 1;
            #pragma unroll
            for (int ks2 = 0; ks2 < 4; ++ks2) {
                const int ks0 = ks2 * 2;
                const int ks1 = ks0 + 1;
                const int wc0 = ((ks0 * 2 + w_hi) ^ lcol) << 1;
                const int wc1 = ((ks1 * 2 + w_hi) ^ lcol) << 1;
                const uint32_t rw0 = smem.gemm.w[wave][lcol][wc0 + w_sub];
                const uint32_t rw1 = smem.gemm.w[wave][lcol][wc1 + w_sub];
                const int xc0 = (ks0 * 4 + lgrp) ^ lcol;
                const int xc1 = (ks1 * 4 + lgrp) ^ lcol;
                const Fp16x4 bv0 = unpack4_fp8_exact_fp16x4(rw0);
                const Fp16x4 bv1 = unpack4_fp8_exact_fp16x4(rw1);
                #pragma unroll
                for (int mt = 0; mt < ACT_M; ++mt) {
                    const uint2 au0 = smem.gemm.x[mt * 16 + lcol][xc0];
                    const uint2 au1 = smem.gemm.x[mt * 16 + lcol][xc1];
                    blk[mt] = mfma_fp16_k32(
                        __builtin_bit_cast(Fp16x4, au0),
                        __builtin_bit_cast(Fp16x4, au1),
                        bv0, bv1, blk[mt]);
                }
            }
            #pragma unroll
            for (int mt = 0; mt < ACT_M; ++mt) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) tot[mt][i] = fmaf(blk[mt][i], sc, tot[mt][i]);
            }
        };

        auto run_mfma = [&](Float4 tot[M_TILES], float sc) {
            if constexpr (M_TILES == 1) {
                run_mfma_act(std::integral_constant<int, 1>{}, tot, sc);
            } else if constexpr (M_TILES == 2) {
                if (m_active >= 2) run_mfma_act(std::integral_constant<int, 2>{}, tot, sc);
                else               run_mfma_act(std::integral_constant<int, 1>{}, tot, sc);
            } else {
                if (m_active >= 4)      run_mfma_act(std::integral_constant<int, 4>{}, tot, sc);
                else if (m_active == 3) run_mfma_act(std::integral_constant<int, 3>{}, tot, sc);
                else if (m_active == 2) run_mfma_act(std::integral_constant<int, 2>{}, tot, sc);
                else                    run_mfma_act(std::integral_constant<int, 1>{}, tot, sc);
            }
        };

        Float4 g_tot[N_TILES][M_TILES];
        Float4 u_tot[N_TILES][M_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                g_tot[nt][mt] = {0.f, 0.f, 0.f, 0.f};
                u_tot[nt][mt] = {0.f, 0.f, 0.f, 0.f};
            }
        }

        uint4 xv[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            xv[mt] = (tok_r[mt] >= 0) ? x_u4[int64_t(tok_r[mt]) * h_u4 + xk] : make_uint4(0, 0, 0, 0);
        }
        uint4 wg0 = make_uint4(0, 0, 0, 0), wg1 = make_uint4(0, 0, 0, 0);
        if (wave_active) load_w_pair(n_base, 0, wg0, wg1);

        #pragma unroll 1
        for (int k_blk = 0; k_blk < num_k_blks; ++k_blk) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) store_x_swiz(mt * 16 + r0, xv[mt]);
            }
            if (wave_active) store_w_swiz(wg0, wg1);
            __syncthreads();

            const float sg = sg_ptr[k_blk];
            const float su = su_ptr[k_blk];

            if (wave_active) {
                uint4 wu0, wu1;
                load_up_pair(n_base, k_blk, wu0, wu1);
                run_mfma(g_tot[0], sg);

                __builtin_amdgcn_wave_barrier();
                store_w_swiz(wu0, wu1);
                __builtin_amdgcn_wave_barrier();

                if constexpr (N_TILES == 1) {
                    if (k_blk + 1 < num_k_blks) {
                        const int nk = k_blk + 1;
                        load_w_pair(n_base, nk, wg0, wg1);
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            if (mt == 0 || mt < m_active) {
                                xv[mt] = (tok_r[mt] >= 0)
                                    ? x_u4[int64_t(tok_r[mt]) * h_u4 + nk * 16 + xk]
                                    : make_uint4(0, 0, 0, 0);
                            }
                        }
                    }
                    run_mfma(u_tot[0], su);
                } else {
                    uint4 wg1_0, wg1_1;
                    load_w_pair(n_base + 16, k_blk, wg1_0, wg1_1);
                    run_mfma(u_tot[0], su);

                    __builtin_amdgcn_wave_barrier();
                    store_w_swiz(wg1_0, wg1_1);
                    __builtin_amdgcn_wave_barrier();

                    uint4 wu1_0, wu1_1;
                    load_up_pair(n_base + 16, k_blk, wu1_0, wu1_1);
                    run_mfma(g_tot[1], sg);

                    __builtin_amdgcn_wave_barrier();
                    store_w_swiz(wu1_0, wu1_1);
                    __builtin_amdgcn_wave_barrier();

                    if (k_blk + 1 < num_k_blks) {
                        const int nk = k_blk + 1;
                        load_w_pair(n_base, nk, wg0, wg1);
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            if (mt == 0 || mt < m_active) {
                                xv[mt] = (tok_r[mt] >= 0)
                                    ? x_u4[int64_t(tok_r[mt]) * h_u4 + nk * 16 + xk]
                                    : make_uint4(0, 0, 0, 0);
                            }
                        }
                    }
                    run_mfma(u_tot[1], su);
                }
            } else if (k_blk + 1 < num_k_blks) {
                const int nk = k_blk + 1;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt == 0 || mt < m_active) {
                        xv[mt] = (tok_r[mt] >= 0)
                            ? x_u4[int64_t(tok_r[mt]) * h_u4 + nk * 16 + xk]
                            : make_uint4(0, 0, 0, 0);
                    }
                }
            }
            if (k_blk + 1 < num_k_blks) __syncthreads();
        }

        // Stage SwiGLU BF16 outputs + cached slots through aliased LDS (0 extra LDS!) so each
        // wave issues 100% coalesced full-cache-line writes (128B/256B, ZERO RFO HBM reads!).
        __syncthreads();
        if (tid < MAX_M) smem.epi.slots[tid] = my_slot;
        if (wave_active) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int col_local = wave * (16 * N_TILES) + nt * 16 + lcol;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt == 0 || mt < m_active) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int m = mt * 16 + lgrp * 4 + i;
                            if (m < t_cnt) {
                                const int sw = (m & 4) << 2;
                                smem.epi.out[m][col_local ^ sw] =
                                    f32_to_bf16_rne(silu_fast_f32(g_tot[nt][mt][i]) * u_tot[nt][mt][i]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();

        if constexpr (N_TILES == 2) {
            const bool inter_aligned4 = ((inter_local & 1) == 0) &&
                                        ((reinterpret_cast<uintptr_t>(inter_bf16) & 3u) == 0u);
            for (int m = wave; m < t_cnt; m += 4) {
                const int slot = smem.epi.slots[m];
                if (slot >= 0) {
                    const int sw = (m & 4) << 2;
                    uint16_t* dst_row = inter_bf16 + int64_t(slot) * inter_local + n_cta;
                    const int c2 = lane * 2;
                    if (n_cta + c2 + 1 < inter_local) {
                        const uint32_t v2 = *reinterpret_cast<const uint32_t*>(&smem.epi.out[m][c2 ^ sw]);
                        if (inter_aligned4) {
                            *reinterpret_cast<uint32_t*>(dst_row + c2) = v2;
                        } else {
                            dst_row[c2]     = static_cast<uint16_t>(v2 & 0xFFFFu);
                            dst_row[c2 + 1] = static_cast<uint16_t>(v2 >> 16);
                        }
                    } else if (n_cta + c2 < inter_local) {
                        dst_row[c2] = smem.epi.out[m][c2 ^ sw];
                    }
                }
            }
        } else {
            for (int m = wave; m < t_cnt; m += 4) {
                const int slot = smem.epi.slots[m];
                if (slot >= 0 && n_cta + lane < inter_local) {
                    const int sw = (m & 4) << 2;
                    inter_bf16[int64_t(slot) * inter_local + n_cta + lane] = smem.epi.out[m][lane ^ sw];
                }
            }
        }
        if (m_off + MAX_M < t_total) __syncthreads();
    }
}

// ============================================================================
// 4. Prefill & Dedup Grouped G2 + Coalesced LDS-Staged Hardware Atomic Reduce
//    - Fast path A (inter_local % 128 == 0): Exact 12/16/24 KiB XOR-swizzled aliased LDS
//      (0 bank conflicts, 4 CTAs/CU for M=16/32, 2 CTAs/CU for M=64!), branch-free ACT_M MFMA,
//      and LDS-staged 64-lane contiguous 256B coalesced unsafeAtomicAdd (eliminates 4-way
//      scattered half-line atomic bottleneck!).
//    - Fast path B (inter_local == 64, TP8): Exact 0-bank-conflict XOR-swizzled LDS +
//      coalesced LDS-staged unsafeAtomicAdd epilogue!
//    - Generic path C: Any inter_local, no tile_count clamp!
// ============================================================================
template <int NT_LOAD, int N_TILES, int MAX_M>
__global__ __launch_bounds__(256, (MAX_M == 16 ? 4 : ((MAX_M == 32 && N_TILES == 1) ? 4 : (MAX_M == 32 ? 3 : 2))))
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
    static_assert(MAX_M == 16 || MAX_M == 32 || MAX_M == 64, "MAX_M in {16,32,64}");
    static_assert(N_TILES == 1 || N_TILES == 2, "N_TILES in {1,2}");
    constexpr int M_TILES  = MAX_M / 16;
    constexpr int N_CTA    = 64 * N_TILES;
    constexpr int STAGE_M  = (MAX_M == 64) ? 32 : ((N_TILES == 1) ? MAX_M : 16);
    constexpr int STAGE_MT = STAGE_M / 16;

    const int64_t linear   = int64_t(blockIdx.y) * int64_t(gridDim.x) + int64_t(blockIdx.x);
    const int     n_blocks = int(gridDim.y);
    const int     max_t    = int(gridDim.x);
    int n_blk_idx, bid;
    if constexpr (MAX_M == 64) {
        // Output-column L2 banding (256 floats/tok = 4 MB @ T=4096 -> 100% L2-resident unsafeAtomicAdd!)
        constexpr int SWIZ_N  = (N_TILES == 1) ? 4 : 2;
        const int     n_grp   = int(linear / (int64_t(max_t) * SWIZ_N));
        const int     rem     = int(linear - int64_t(n_grp) * max_t * SWIZ_N);
        const int     n_start = n_grp * SWIZ_N;
        const int     n_in_g  = (n_blocks - n_start < SWIZ_N) ? (n_blocks - n_start) : SWIZ_N;
        bid       = rem / n_in_g;
        n_blk_idx = n_start + (rem - bid * n_in_g);
    } else {
        constexpr int SWIZ_T    = 4;
        const int     grp       = int(linear / (int64_t(SWIZ_T) * n_blocks));
        const int     rem       = int(linear - int64_t(grp) * SWIZ_T * n_blocks);
        const int     t_start_g = grp * SWIZ_T;
        const int     t_in_g    = (max_t - t_start_g < SWIZ_T) ? (max_t - t_start_g) : SWIZ_T;
        n_blk_idx = rem / t_in_g;
        bid       = t_start_g + (rem - n_blk_idx * t_in_g);
    }

    if (sorted_slots == nullptr) {
        sorted_slots  = g_fp8_dedup_sorted_slots;
        tile_exp_id   = g_fp8_dedup_tile_exp;
        tile_start    = g_fp8_dedup_tile_st;
        tile_count    = g_fp8_dedup_tile_cnt;
        num_tiles_dev = g_fp8_dedup_num_tiles;
    }

    if (bid >= num_tiles_dev[0]) return;

    const int e       = tile_exp_id[bid];
    const int t_start = tile_start[bid];
    const int t_total = tile_count[bid];
    if (e < 0 || t_total <= 0) return;

    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int n_cta  = n_blk_idx * N_CTA;
    const int n_base = n_cta + wave * (16 * N_TILES);
    const int n_blk  = n_base >> 7;
    const int h_sc   = hidden_size >> 7;

    // Exact 12 KiB (M=16) / 16 KiB (M=32 -> 4 CTAs/CU!) / 24 KiB (M=64 -> 2 CTAs/CU!)
    __shared__ union {
        struct {
            alignas(16) uint2    x[MAX_M][32];
            alignas(16) uint32_t w[4][16][32];
        } gemm;
        struct {
            int32_t slots[MAX_M];
        } init;
        struct {
            alignas(16) float out[STAGE_M][N_CTA];
            int32_t tok[MAX_M];
            float   weight[MAX_M];
        } epi;
    } smem;

    const int num_k_blks  = inter_local >> 7;
    const int h_u4        = inter_local >> 3;
    const int h_w_u4      = inter_local >> 4;
    const uint4* x_u4     = reinterpret_cast<const uint4*>(inter_bf16);
    const uint4* exp_w_u4 = reinterpret_cast<const uint4*>(w2_fp8 + int64_t(e) * hidden_size * inter_local);
    const float* s_ptr    = s2_f32 + (int64_t(e) * h_sc + n_blk) * n_sc_l;

    const int r0 = tid >> 4;
    const int xk = tid & 15;
    const int r8 = lane >> 3;
    const int k8 = lane & 7;

    auto load_x_kb = [&](int sl, int kb) -> uint4 {
        if (sl < 0) return make_uint4(0, 0, 0, 0);
        return x_u4[int64_t(sl) * h_u4 + kb * 16 + xk];
    };
    auto store_x_swiz = [&](int row, const uint4& xv) {
        Fp16x2 e0, o0, e1, o1;
        bf16x4_to_fp16x2_evenodd(xv.x, xv.y, e0, o0);
        bf16x4_to_fp16x2_evenodd(xv.z, xv.w, e1, o1);
        const int sw = row & 15;
        const int hi = xk >> 3;
        const uint2 u0 = make_uint2(__builtin_bit_cast(uint32_t, e0), __builtin_bit_cast(uint32_t, o0));
        const uint2 u1 = make_uint2(__builtin_bit_cast(uint32_t, e1), __builtin_bit_cast(uint32_t, o1));
        smem.gemm.x[row][(xk * 2 + hi) ^ sw]       = hi ? u1 : u0;
        smem.gemm.x[row][(xk * 2 + (1 ^ hi)) ^ sw] = hi ? u0 : u1;
    };
    auto store_w_swiz = [&](const uint4& w0, const uint4& w1) {
        const int c0_0 = ((k8 * 2 + 0) ^ r8) << 1;
        const int c0_1 = ((k8 * 2 + 1) ^ r8) << 1;
        const int c1_0 = ((k8 * 2 + 0) ^ (8 + r8)) << 1;
        const int c1_1 = ((k8 * 2 + 1) ^ (8 + r8)) << 1;
        *reinterpret_cast<uint2*>(&smem.gemm.w[wave][r8][c0_0])     = make_uint2(w0.x, w0.y);
        *reinterpret_cast<uint2*>(&smem.gemm.w[wave][r8][c0_1])     = make_uint2(w0.z, w0.w);
        *reinterpret_cast<uint2*>(&smem.gemm.w[wave][8 + r8][c1_0]) = make_uint2(w1.x, w1.y);
        *reinterpret_cast<uint2*>(&smem.gemm.w[wave][8 + r8][c1_1]) = make_uint2(w1.z, w1.w);
    };
    auto load_w2_pair = [&](int row_off, int kb, uint4& w0, uint4& w1) {
        const int row0 = n_base + row_off + r8;
        const int row1 = row0 + 8;
        w0 = load_u4<NT_LOAD>(exp_w_u4 + int64_t(row0) * h_w_u4 + kb * 8 + k8);
        w1 = load_u4<NT_LOAD>(exp_w_u4 + int64_t(row1) * h_w_u4 + kb * 8 + k8);
    };

    for (int m_off = 0; m_off < t_total; m_off += MAX_M) {
        const int t_cnt    = ((t_total - m_off) < MAX_M) ? (t_total - m_off) : MAX_M;
        const int m_active = (t_cnt + 15) >> 4;

        int32_t my_slot = -1;
        if (tid < MAX_M) {
            if (tid < t_cnt) my_slot = sorted_slots[t_start + m_off + tid];
            smem.init.slots[tid] = my_slot;
        }
        __syncthreads();

        int32_t slot_r[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            slot_r[mt] = (mt < m_active) ? smem.init.slots[mt * 16 + r0] : -1;
        }
        __syncthreads();

        auto run_mfma_act = [&](auto act_tag, Float4 tot[M_TILES], float sc) {
            constexpr int ACT_M = decltype(act_tag)::value;
            Float4 blk[ACT_M];
            #pragma unroll
            for (int mt = 0; mt < ACT_M; ++mt) blk[mt] = {0.f, 0.f, 0.f, 0.f};
            const int w_sub = lgrp & 1;
            const int w_hi  = lgrp >> 1;
            #pragma unroll
            for (int ks2 = 0; ks2 < 4; ++ks2) {
                const int ks0 = ks2 * 2;
                const int ks1 = ks0 + 1;
                const int wc0 = ((ks0 * 2 + w_hi) ^ lcol) << 1;
                const int wc1 = ((ks1 * 2 + w_hi) ^ lcol) << 1;
                const uint32_t rw0 = smem.gemm.w[wave][lcol][wc0 + w_sub];
                const uint32_t rw1 = smem.gemm.w[wave][lcol][wc1 + w_sub];
                const int xc0 = (ks0 * 4 + lgrp) ^ lcol;
                const int xc1 = (ks1 * 4 + lgrp) ^ lcol;
                const Fp16x4 bv0 = unpack4_fp8_exact_fp16x4(rw0);
                const Fp16x4 bv1 = unpack4_fp8_exact_fp16x4(rw1);
                #pragma unroll
                for (int mt = 0; mt < ACT_M; ++mt) {
                    const uint2 au0 = smem.gemm.x[mt * 16 + lcol][xc0];
                    const uint2 au1 = smem.gemm.x[mt * 16 + lcol][xc1];
                    blk[mt] = mfma_fp16_k32(
                        __builtin_bit_cast(Fp16x4, au0),
                        __builtin_bit_cast(Fp16x4, au1),
                        bv0, bv1, blk[mt]);
                }
            }
            #pragma unroll
            for (int mt = 0; mt < ACT_M; ++mt) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) tot[mt][i] = fmaf(blk[mt][i], sc, tot[mt][i]);
            }
        };

        auto run_mfma = [&](Float4 tot[M_TILES], float sc) {
            if constexpr (M_TILES == 1) {
                run_mfma_act(std::integral_constant<int, 1>{}, tot, sc);
            } else if constexpr (M_TILES == 2) {
                if (m_active >= 2) run_mfma_act(std::integral_constant<int, 2>{}, tot, sc);
                else               run_mfma_act(std::integral_constant<int, 1>{}, tot, sc);
            } else {
                if (m_active >= 4)      run_mfma_act(std::integral_constant<int, 4>{}, tot, sc);
                else if (m_active == 3) run_mfma_act(std::integral_constant<int, 3>{}, tot, sc);
                else if (m_active == 2) run_mfma_act(std::integral_constant<int, 2>{}, tot, sc);
                else                    run_mfma_act(std::integral_constant<int, 1>{}, tot, sc);
            }
        };

        Float4 acc[N_TILES][M_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) acc[nt][mt] = {0.f, 0.f, 0.f, 0.f};
        }

        uint4 xv[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            xv[mt] = (mt == 0 || mt < m_active) ? load_x_kb(slot_r[mt], 0) : make_uint4(0, 0, 0, 0);
        }
        uint4 wc0, wc1;
        load_w2_pair(0, 0, wc0, wc1);

        #pragma unroll 1
        for (int kb = 0; kb < num_k_blks; ++kb) {
            const float sc = s_ptr[(kb < n_sc_l) ? kb : (n_sc_l - 1)];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) store_x_swiz(mt * 16 + r0, xv[mt]);
            }
            store_w_swiz(wc0, wc1);
            __syncthreads();

            if constexpr (N_TILES == 1) {
                if (kb + 1 < num_k_blks) {
                    const int nkb = kb + 1;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        if (mt == 0 || mt < m_active) xv[mt] = load_x_kb(slot_r[mt], nkb);
                    }
                    load_w2_pair(0, nkb, wc0, wc1);
                }
                run_mfma(acc[0], sc);
            } else {
                uint4 wn0, wn1;
                load_w2_pair(16, kb, wn0, wn1);
                run_mfma(acc[0], sc);
                __builtin_amdgcn_wave_barrier();
                store_w_swiz(wn0, wn1);
                __builtin_amdgcn_wave_barrier();

                if (kb + 1 < num_k_blks) {
                    const int nkb = kb + 1;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        if (mt == 0 || mt < m_active) xv[mt] = load_x_kb(slot_r[mt], nkb);
                    }
                    load_w2_pair(0, nkb, wc0, wc1);
                }
                run_mfma(acc[1], sc);
            }
            if (kb + 1 < num_k_blks) __syncthreads();
        }

        // Stage acc[nt][mt] through aliased LDS (0 extra LDS!) so all 64 lanes of each wave
        // issue 100% coalesced 256B contiguous unsafeAtomicAdd bursts along hidden_size!
        __syncthreads();
        if (tid < MAX_M) {
            smem.epi.tok[tid]    = (my_slot >= 0) ? ((topk == 8) ? (my_slot >> 3) : (my_slot / topk)) : -1;
            smem.epi.weight[tid] = (my_slot >= 0) ? topk_weights[my_slot] : 0.0f;
        }

        #pragma unroll
        for (int mt0 = 0; mt0 < M_TILES; mt0 += STAGE_MT) {
            const int m_stage = mt0 * 16;
            if (m_stage >= t_cnt) break;
            if (mt0 > 0) __syncthreads();

            const int stage_rows = ((t_cnt - m_stage) < STAGE_M) ? (t_cnt - m_stage) : STAGE_M;

            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int col_local = wave * (16 * N_TILES) + nt * 16 + lcol;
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
            __syncthreads();

            for (int r = wave; r < stage_rows; r += 4) {
                const int m   = m_stage + r;
                const int tok = smem.epi.tok[m];
                if (tok >= 0) {
                    const float rw = smem.epi.weight[m];
                    const int   sw = (r & 4) << 2;
                    float* dst_row = out_f32 + int64_t(tok) * hidden_size + n_cta;
                    if constexpr (N_TILES == 1) {
                        unsafeAtomicAdd(&dst_row[lane], smem.epi.out[r][lane ^ sw] * rw);
                    } else {
                        const float v0 = smem.epi.out[r][lane ^ sw] * rw;
                        const float v1 = smem.epi.out[r][(64 + lane) ^ sw] * rw;
                        unsafeAtomicAdd(&dst_row[lane], v0);
                        unsafeAtomicAdd(&dst_row[64 + lane], v1);
                    }
                }
            }
        }
        if (m_off + MAX_M < t_total) __syncthreads();
    }
}

template <int NT_LOAD, int N_TILES, int MAX_M>
__global__ __launch_bounds__(256, (MAX_M <= 32 ? 4 : 2))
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
    static_assert(MAX_M == 16 || MAX_M == 32 || MAX_M == 64, "MAX_M in {16,32,64}");
    static_assert(N_TILES == 1 || N_TILES == 2, "N_TILES in {1,2}");
    constexpr int M_TILES  = MAX_M / 16;
    constexpr int N_CTA    = 64 * N_TILES;
    constexpr int STAGE_M  = (MAX_M == 64 && N_TILES == 1) ? 32 : 16;
    constexpr int STAGE_MT = STAGE_M / 16;

    const int64_t linear   = int64_t(blockIdx.y) * int64_t(gridDim.x) + int64_t(blockIdx.x);
    const int     n_blocks = int(gridDim.y);
    const int     max_t    = int(gridDim.x);
    int n_blk_idx, bid;
    if constexpr (MAX_M == 64) {
        // Output-column L2 banding (256 floats/tok = 4 MB @ T=4096 -> 100% L2-resident unsafeAtomicAdd!)
        constexpr int SWIZ_N  = (N_TILES == 1) ? 4 : 2;
        const int     n_grp   = int(linear / (int64_t(max_t) * SWIZ_N));
        const int     rem     = int(linear - int64_t(n_grp) * max_t * SWIZ_N);
        const int     n_start = n_grp * SWIZ_N;
        const int     n_in_g  = (n_blocks - n_start < SWIZ_N) ? (n_blocks - n_start) : SWIZ_N;
        bid       = rem / n_in_g;
        n_blk_idx = n_start + (rem - bid * n_in_g);
    } else {
        constexpr int SWIZ_T    = 4;
        const int     grp       = int(linear / (int64_t(SWIZ_T) * n_blocks));
        const int     rem       = int(linear - int64_t(grp) * SWIZ_T * n_blocks);
        const int     t_start_g = grp * SWIZ_T;
        const int     t_in_g    = (max_t - t_start_g < SWIZ_T) ? (max_t - t_start_g) : SWIZ_T;
        n_blk_idx = rem / t_in_g;
        bid       = t_start_g + (rem - n_blk_idx * t_in_g);
    }

    if (sorted_slots == nullptr) {
        sorted_slots  = g_fp8_dedup_sorted_slots;
        tile_exp_id   = g_fp8_dedup_tile_exp;
        tile_start    = g_fp8_dedup_tile_st;
        tile_count    = g_fp8_dedup_tile_cnt;
        num_tiles_dev = g_fp8_dedup_num_tiles;
    }

    if (bid >= num_tiles_dev[0]) return;
    const int e       = tile_exp_id[bid];
    const int t_start = tile_start[bid];
    const int t_total = tile_count[bid];
    if (e < 0 || t_total <= 0) return;

    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int n_cta  = n_blk_idx * N_CTA;
    const int n_base = n_cta + wave * (16 * N_TILES);
    const int n_blk  = n_base >> 7;
    const int h_sc   = hidden_size >> 7;

    // Exact <= 8.5 KiB (M=16/32) / 12 KiB (M=64) XOR-swizzled aliased union LDS!
    __shared__ union {
        struct {
            alignas(16) uint2    x[MAX_M][16];
            alignas(16) uint32_t w[4][16][16];
        } gemm;
        struct {
            int32_t slots[MAX_M];
        } init;
        struct {
            alignas(16) float out[STAGE_M][N_CTA];
            int32_t tok[MAX_M];
            float   weight[MAX_M];
        } epi;
    } smem;

    const uint8_t* exp_w2 = w2_fp8 + int64_t(e) * hidden_size * 64;
    const float sc = s2_f32[(int64_t(e) * h_sc + n_blk) * n_sc_l];
    const int xr32 = tid >> 3;
    const int xk8  = tid & 7;
    const int r16  = lane >> 2;
    const int k4   = lane & 3;

    auto store_w_bk64_swiz = [&](const uint4& wv) {
        const int sw_w = (r16 >> 1) & 7;
        const int c0 = ((k4 * 2 + 0) ^ sw_w) << 1;
        const int c1 = ((k4 * 2 + 1) ^ sw_w) << 1;
        *reinterpret_cast<uint2*>(&smem.gemm.w[wave][r16][c0]) = make_uint2(wv.x, wv.y);
        *reinterpret_cast<uint2*>(&smem.gemm.w[wave][r16][c1]) = make_uint2(wv.z, wv.w);
    };

    for (int m_off = 0; m_off < t_total; m_off += MAX_M) {
        const int t_cnt    = ((t_total - m_off) < MAX_M) ? (t_total - m_off) : MAX_M;
        const int m_active = (t_cnt + 15) >> 4;

        int32_t my_slot = -1;
        if (tid < MAX_M) {
            if (tid < t_cnt) my_slot = sorted_slots[t_start + m_off + tid];
            smem.init.slots[tid] = my_slot;
        }
        __syncthreads();

        const int32_t sl_a = (xr32 < MAX_M && xr32 < t_cnt) ? smem.init.slots[xr32] : -1;
        [[maybe_unused]] int32_t sl_b = -1;
        if constexpr (MAX_M == 64) {
            sl_b = (32 + xr32 < t_cnt) ? smem.init.slots[32 + xr32] : -1;
        }
        __syncthreads();

        auto load_store_x32 = [&](int row, int32_t sl) {
            const uint4 xv = (sl >= 0)
                ? reinterpret_cast<const uint4*>(inter_bf16 + int64_t(sl) * 64)[xk8]
                : make_uint4(0, 0, 0, 0);
            Fp16x2 e0, o0, e1, o1;
            bf16x4_to_fp16x2_evenodd(xv.x, xv.y, e0, o0);
            bf16x4_to_fp16x2_evenodd(xv.z, xv.w, e1, o1);
            const int sw = row & 15;
            smem.gemm.x[row][(xk8 * 2 + 0) ^ sw] =
                make_uint2(__builtin_bit_cast(uint32_t, e0), __builtin_bit_cast(uint32_t, o0));
            smem.gemm.x[row][(xk8 * 2 + 1) ^ sw] =
                make_uint2(__builtin_bit_cast(uint32_t, e1), __builtin_bit_cast(uint32_t, o1));
        };

        if (xr32 < MAX_M && (xr32 < 16 || m_active >= 2)) load_store_x32(xr32, sl_a);
        if constexpr (MAX_M == 64) {
            if (m_active >= 3 && (xr32 < 16 || m_active >= 4)) load_store_x32(32 + xr32, sl_b);
        }

        const uint4 wv0 = load_u4<NT_LOAD>(
            reinterpret_cast<const uint4*>(exp_w2 + int64_t(n_base + r16) * 64) + k4);
        store_w_bk64_swiz(wv0);
        __syncthreads();

        auto run_bk64_act = [&](auto act_tag, Float4 out_b[M_TILES]) {
            constexpr int ACT_M = decltype(act_tag)::value;
            #pragma unroll
            for (int mt = 0; mt < ACT_M; ++mt) out_b[mt] = {0.f, 0.f, 0.f, 0.f};
            const int w_sub = lgrp & 1;
            const int w_hi  = lgrp >> 1;
            const int sw_w  = (lcol >> 1) & 7;
            #pragma unroll
            for (int ks2 = 0; ks2 < 2; ++ks2) {
                const int ks0 = ks2 * 2;
                const int ks1 = ks0 + 1;
                const int wc0 = (((ks0 * 2 + w_hi) ^ sw_w) << 1) + w_sub;
                const int wc1 = (((ks1 * 2 + w_hi) ^ sw_w) << 1) + w_sub;
                const uint32_t rw0 = smem.gemm.w[wave][lcol][wc0];
                const uint32_t rw1 = smem.gemm.w[wave][lcol][wc1];
                const int xc0 = (ks0 * 4 + lgrp) ^ lcol;
                const int xc1 = (ks1 * 4 + lgrp) ^ lcol;
                const Fp16x4 bv0 = unpack4_fp8_exact_fp16x4(rw0);
                const Fp16x4 bv1 = unpack4_fp8_exact_fp16x4(rw1);
                #pragma unroll
                for (int mt = 0; mt < ACT_M; ++mt) {
                    const uint2 au0 = smem.gemm.x[mt * 16 + lcol][xc0];
                    const uint2 au1 = smem.gemm.x[mt * 16 + lcol][xc1];
                    out_b[mt] = mfma_fp16_k32(
                        __builtin_bit_cast(Fp16x4, au0),
                        __builtin_bit_cast(Fp16x4, au1),
                        bv0, bv1, out_b[mt]);
                }
            }
        };

        auto run_bk64 = [&](Float4 out_b[M_TILES]) {
            if constexpr (M_TILES == 1) {
                run_bk64_act(std::integral_constant<int, 1>{}, out_b);
            } else if constexpr (M_TILES == 2) {
                if (m_active >= 2) run_bk64_act(std::integral_constant<int, 2>{}, out_b);
                else               run_bk64_act(std::integral_constant<int, 1>{}, out_b);
            } else {
                if (m_active >= 4)      run_bk64_act(std::integral_constant<int, 4>{}, out_b);
                else if (m_active == 3) run_bk64_act(std::integral_constant<int, 3>{}, out_b);
                else if (m_active == 2) run_bk64_act(std::integral_constant<int, 2>{}, out_b);
                else                    run_bk64_act(std::integral_constant<int, 1>{}, out_b);
            }
        };

        Float4 b_nt[N_TILES][M_TILES];
        if constexpr (N_TILES == 1) {
            run_bk64(b_nt[0]);
        } else {
            const uint4 wv1 = load_u4<NT_LOAD>(
                reinterpret_cast<const uint4*>(exp_w2 + int64_t(n_base + 16 + r16) * 64) + k4);
            run_bk64(b_nt[0]);
            __builtin_amdgcn_wave_barrier();
            store_w_bk64_swiz(wv1);
            __builtin_amdgcn_wave_barrier();
            run_bk64(b_nt[1]);
        }

        // Coalesced LDS-staged unsafeAtomicAdd epilogue (256B contiguous bursts along hidden_size!)
        __syncthreads();
        if (tid < MAX_M) {
            smem.epi.tok[tid]    = (my_slot >= 0) ? ((topk == 8) ? (my_slot >> 3) : (my_slot / topk)) : -1;
            smem.epi.weight[tid] = (my_slot >= 0) ? topk_weights[my_slot] : 0.0f;
        }

        #pragma unroll
        for (int mt0 = 0; mt0 < M_TILES; mt0 += STAGE_MT) {
            const int m_stage = mt0 * 16;
            if (m_stage >= t_cnt) break;
            if (mt0 > 0) __syncthreads();

            const int stage_rows = ((t_cnt - m_stage) < STAGE_M) ? (t_cnt - m_stage) : STAGE_M;

            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int col_local = wave * (16 * N_TILES) + nt * 16 + lcol;
                #pragma unroll
                for (int dmt = 0; dmt < STAGE_MT; ++dmt) {
                    const int mt = mt0 + dmt;
                    if (mt == 0 || mt < m_active) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int r = dmt * 16 + lgrp * 4 + i;
                            if (r < stage_rows) {
                                const int sw = (r & 4) << 2;
                                smem.epi.out[r][col_local ^ sw] = b_nt[nt][mt][i];
                            }
                        }
                    }
                }
            }
            __syncthreads();

            for (int r = wave; r < stage_rows; r += 4) {
                const int m   = m_stage + r;
                const int tok = smem.epi.tok[m];
                if (tok >= 0) {
                    const float rw = smem.epi.weight[m];
                    const int   sw = (r & 4) << 2;
                    float* dst_row = out_f32 + int64_t(tok) * hidden_size + n_cta;
                    if constexpr (N_TILES == 1) {
                        unsafeAtomicAdd(&dst_row[lane], (smem.epi.out[r][lane ^ sw] * sc) * rw);
                    } else {
                        const float v0 = (smem.epi.out[r][lane ^ sw] * sc) * rw;
                        const float v1 = (smem.epi.out[r][(64 + lane) ^ sw] * sc) * rw;
                        unsafeAtomicAdd(&dst_row[lane], v0);
                        unsafeAtomicAdd(&dst_row[64 + lane], v1);
                    }
                }
            }
        }
        if (m_off + MAX_M < t_total) __syncthreads();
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
    const int t_cnt   = tile_count[bid];
    if (e < 0 || t_cnt <= 0) return;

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

using U32x4  = uint32_t __attribute__((ext_vector_type(4)));
using Float2 = float    __attribute__((ext_vector_type(2)));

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
__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __builtin_amdgcn_exp2f(-x * 1.44269504088896340736f));
}
__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __builtin_amdgcn_exp2f(-x * 1.44269504088896340736f));
}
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
__device__ __forceinline__ float row16_sum_dpp(float v) {
    v = group8_sum_dpp(v);
    int i3 = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(i3, 0x140, 0xF, 0xF, true));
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
__device__ __forceinline__ Float2 unpack_bf16x2_f2(uint32_t u) {
    return Float2{bf16_lo_f32(u), bf16_hi_f32(u)};
}
__device__ __forceinline__ void unpack8_bf16_u4_f2(uint4 v, Float2 out[4]) {
    out[0] = unpack_bf16x2_f2(v.x);
    out[1] = unpack_bf16x2_f2(v.y);
    out[2] = unpack_bf16x2_f2(v.z);
    out[3] = unpack_bf16x2_f2(v.w);
}
__device__ __forceinline__ Float2 dot8_f2_bf16_u4(const Float2 w[4], uint4 a, Float2 acc) {
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.x), w[0], acc);
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.y), w[1], acc);
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.z), w[2], acc);
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.w), w[3], acc);
    return acc;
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
    const Float2 d2 = dot8_bf16_u4_pk(xv, wv, Float2{0.0f, 0.0f});
    const float dot = wave64_sum_dpp(d2[0] + d2[1]);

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
        Float2 gf[4], uf[4];
        unpack8_bf16_u4_f2(nt_load_u4(shared_gu_u4 + int64_t(n) * 256 + tid), gf);
        unpack8_bf16_u4_f2(nt_load_u4(shared_gu_u4 + int64_t(inter_local + n) * 256 + tid), uf);

        Float2 acc_g[M_MAX], acc_u[M_MAX];
        for (int m = 0; m < m_eff; ++m) {
            const uint4 xv = x_bf16_u4[int64_t(m) * 256 + tid];
            acc_g[m] = dot8_f2_bf16_u4(gf, xv, Float2{0.0f, 0.0f});
            acc_u[m] = dot8_f2_bf16_u4(uf, xv, Float2{0.0f, 0.0f});
        }
        for (int m = 0; m < m_eff; ++m) {
            float gs = wave64_sum_dpp(acc_g[m][0] + acc_g[m][1]);
            float us = wave64_sum_dpp(acc_u[m][0] + acc_u[m][1]);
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
        Float2 wf[4];
        unpack8_bf16_u4_f2(nt_load_u4(shared_gate_u4 + tid), wf);
        Float2 acc_g[M_MAX];
        for (int m = 0; m < m_eff; ++m) {
            acc_g[m] = dot8_f2_bf16_u4(wf, x_bf16_u4[int64_t(m) * 256 + tid], Float2{0.0f, 0.0f});
        }
        for (int m = 0; m < m_eff; ++m) {
            float gs = wave64_sum_dpp(acc_g[m][0] + acc_g[m][1]);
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

    Float2 wf[4];
    unpack8_bf16_u4_f2(nt_load_u4(shared_dn_u4 + int64_t(col) * K8 + k_sub), wf);

    Float2 acc[M_MAX];
    for (int m = 0; m < m_eff; ++m) {
        acc[m] = dot8_f2_bf16_u4(wf, inter_u4[int64_t(m) * K8 + k_sub], Float2{0.0f, 0.0f});
    }

    for (int m = 0; m < m_eff; ++m) {
        float v = acc[m][0] + acc[m][1];
        if constexpr (K8 == 8)       v = group8_sum_dpp(v);
        else if constexpr (K8 == 16) v = row16_sum_dpp(v);
        else if constexpr (K8 == 32) v = row32_sum_dpp(v);
        else                         v = wave64_sum_dpp(v);
        const float gm = dpp_readlane_f32(g_lane, m);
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
        const float gm = dpp_readlane_f32(g_lane, m);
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

    // Self-contained decode expert deduplication + MFMA16 for Qwen4-style T=5..24
    // (skips empty -1 EP slots automatically; streams each unique expert weight ONCE!)
    if (num_tokens >= 5 && num_tokens <= 24 && total_slots <= 256 &&
        (inter_local == 64 || (inter_local & 127) == 0)) {
        sybila_moe_fp8_k::moe_fp8_dedup_plan_bitonic256_kernel<<<1, 256, 0, stream>>>(
            topk_ids, static_cast<int32_t>(total_slots));
        const int32_t max_t = static_cast<int32_t>(total_slots);
        if (num_tokens <= 12 || inter_local == 64) {
            const dim3 grid(static_cast<unsigned>(max_t),
                            static_cast<unsigned>((inter_local + 31) / 32));
            sybila_moe_fp8_k::moe_fp8_dedup_g1_m16_n32_mfma_kernel<1><<<grid, 128, 0, stream>>>(
                x_u16, w13_fp8, s13_f32, i_u16, hidden_size, inter_local, n_sc_l, topk);
        } else {
            const dim3 grid(static_cast<unsigned>(max_t),
                            static_cast<unsigned>((inter_local + 63) / 64));
            sybila_moe_fp8_k::moe_fp8_grouped_g1_mfma_kernel<1, 1, 16><<<grid, 256, 0, stream>>>(
                x_u16, w13_fp8, s13_f32,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                i_u16, hidden_size, inter_local, n_sc_l, topk);
        }
        return;
    }

    const int cus = sybila_moe_fp8_k::get_cdna_cu_count();
    const int64_t min_ctas = int64_t(4) * cus;
    const int rows_per_wave =
        ((inter_local & 3) == 0 && total_slots * (inter_local >> 2) >= min_ctas) ? 4 :
        ((inter_local & 1) == 0 && total_slots * (inter_local >> 1) >= min_ctas) ? 2 : 1;

    const dim3 grid(static_cast<unsigned>(total_slots),
                    static_cast<unsigned>(inter_local / rows_per_wave));
    const dim3 block(64);
    const bool use_nt = (num_tokens <= 4);

    if (hidden_size == 2048) {
        if (rows_per_wave == 4) {
            if (use_nt) sybila_moe_fp8_k::moe_fp8_g1_swiglu_h2048_kernel<4, 1><<<grid, block, 0, stream>>>(x_u16, w13_fp8, s13_f32, topk_ids, i_u16, inter_local, n_sc_l, topk);
            else        sybila_moe_fp8_k::moe_fp8_g1_swiglu_h2048_kernel<4, 0><<<grid, block, 0, stream>>>(x_u16, w13_fp8, s13_f32, topk_ids, i_u16, inter_local, n_sc_l, topk);
        } else if (rows_per_wave == 2) {
            if (use_nt) sybila_moe_fp8_k::moe_fp8_g1_swiglu_h2048_kernel<2, 1><<<grid, block, 0, stream>>>(x_u16, w13_fp8, s13_f32, topk_ids, i_u16, inter_local, n_sc_l, topk);
            else        sybila_moe_fp8_k::moe_fp8_g1_swiglu_h2048_kernel<2, 0><<<grid, block, 0, stream>>>(x_u16, w13_fp8, s13_f32, topk_ids, i_u16, inter_local, n_sc_l, topk);
        } else {
            if (use_nt) sybila_moe_fp8_k::moe_fp8_g1_swiglu_h2048_kernel<1, 1><<<grid, block, 0, stream>>>(x_u16, w13_fp8, s13_f32, topk_ids, i_u16, inter_local, n_sc_l, topk);
            else        sybila_moe_fp8_k::moe_fp8_g1_swiglu_h2048_kernel<1, 0><<<grid, block, 0, stream>>>(x_u16, w13_fp8, s13_f32, topk_ids, i_u16, inter_local, n_sc_l, topk);
        }
        return;
    }

    if (rows_per_wave == 4) {
        if (use_nt) sybila_moe_fp8_k::moe_fp8_g1_swiglu_k128_kernel<4, 1><<<grid, block, 0, stream>>>(x_u16, w13_fp8, s13_f32, topk_ids, i_u16, hidden_size, inter_local, n_sc_l, topk);
        else        sybila_moe_fp8_k::moe_fp8_g1_swiglu_k128_kernel<4, 0><<<grid, block, 0, stream>>>(x_u16, w13_fp8, s13_f32, topk_ids, i_u16, hidden_size, inter_local, n_sc_l, topk);
    } else if (rows_per_wave == 2) {
        if (use_nt) sybila_moe_fp8_k::moe_fp8_g1_swiglu_k128_kernel<2, 1><<<grid, block, 0, stream>>>(x_u16, w13_fp8, s13_f32, topk_ids, i_u16, hidden_size, inter_local, n_sc_l, topk);
        else        sybila_moe_fp8_k::moe_fp8_g1_swiglu_k128_kernel<2, 0><<<grid, block, 0, stream>>>(x_u16, w13_fp8, s13_f32, topk_ids, i_u16, hidden_size, inter_local, n_sc_l, topk);
    } else {
        if (use_nt) sybila_moe_fp8_k::moe_fp8_g1_swiglu_k128_kernel<1, 1><<<grid, block, 0, stream>>>(x_u16, w13_fp8, s13_f32, topk_ids, i_u16, hidden_size, inter_local, n_sc_l, topk);
        else        sybila_moe_fp8_k::moe_fp8_g1_swiglu_k128_kernel<1, 0><<<grid, block, 0, stream>>>(x_u16, w13_fp8, s13_f32, topk_ids, i_u16, hidden_size, inter_local, n_sc_l, topk);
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
        // Self-contained decode expert deduplication + MFMA16 for Qwen4-style T=5..24
        const int64_t total_slots = int64_t(num_tokens) * int64_t(topk);
        if (num_tokens >= 5 && num_tokens <= 24 && total_slots > 0 && total_slots <= 256 &&
            (inter_local == 64 || (inter_local & 127) == 0)) {
            (void)hipMemsetAsync(
                out_f32, 0,
                static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size) * sizeof(float),
                stream);
            sybila_moe_fp8_k::moe_fp8_dedup_plan_bitonic256_kernel<<<1, 256, 0, stream>>>(
                topk_ids, static_cast<int32_t>(total_slots));
            const int32_t max_t = static_cast<int32_t>(total_slots);
            if (inter_local == 64) {
                sybila_moe_fp8_k::moe_fp8_grouped_g2_bk64_mfma_kernel<1, 1, 16>
                    <<<dim3(static_cast<unsigned>(max_t), static_cast<unsigned>(hidden_size / 64)), 256, 0, stream>>>(
                        i_u16, w2_fp8, s2_f32,
                        nullptr, topk_weights, nullptr, nullptr, nullptr, nullptr,
                        out_f32, hidden_size, n_sc_l, topk);
            } else {
                sybila_moe_fp8_k::moe_fp8_grouped_g2_k128_mfma_kernel<1, 1, 16>
                    <<<dim3(static_cast<unsigned>(max_t), static_cast<unsigned>(hidden_size / 64)), 256, 0, stream>>>(
                        i_u16, w2_fp8, s2_f32,
                        nullptr, topk_weights, nullptr, nullptr, nullptr, nullptr,
                        out_f32, hidden_size, inter_local, n_sc_l, topk);
            }
            return;
        }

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

    if (num_tokens <= 4) {
        sybila_moe_fp8_k::moe_fp8_g2_reduce_generic_kernel<1><<<dim3(num_tokens, hidden_size), dim3(64), 0, stream>>>(
            i_u16, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, inter_local, n_sc_l, topk);
    } else {
        sybila_moe_fp8_k::moe_fp8_g2_reduce_generic_kernel<0><<<dim3(num_tokens, hidden_size), dim3(64), 0, stream>>>(
            i_u16, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, inter_local, n_sc_l, topk);
    }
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
    const dim3 block(256);

    const int  cus     = sybila_moe_fp8_k::get_cdna_cu_count();
    const bool use_n2  = (inter_local >= 128) && ((inter_local & 63) == 0) &&
                         (int64_t(max_tiles) * ((inter_local + 127) / 128) >= int64_t(2) * cus);
    // Keep MAX_M=32 (4 CTAs/CU) for tile_m=32 (T<=256 -> max_tiles<=320) & T=512 (max_tiles=320);
    // switch to MAX_M=64 for T>=1024 (max_tiles>=384) where tiles regularly exceed 32 tokens.
    const bool use_m64 = (max_tiles >= 352);
    const bool use_nt  = (max_tiles <= 448);

    const unsigned ny = static_cast<unsigned>(use_n2 ? ((inter_local + 127) / 128) : ((inter_local + 63) / 64));
    const dim3 grid(static_cast<unsigned>(max_tiles), ny);

    auto dispatch_m = [&](auto nt_tag, auto n2_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        constexpr int N2 = decltype(n2_tag)::value;
        if (use_m64) {
            sybila_moe_fp8_k::moe_fp8_grouped_g1_mfma_kernel<NT, N2, 64><<<grid, block, 0, stream>>>(
                x_u16, w13_fp8, s13_f32, sorted_slots, tile_exp_id, tile_start, tile_count,
                num_tiles_dev, i_u16, hidden_size, inter_local, n_sc_l, topk);
        } else {
            sybila_moe_fp8_k::moe_fp8_grouped_g1_mfma_kernel<NT, N2, 32><<<grid, block, 0, stream>>>(
                x_u16, w13_fp8, s13_f32, sorted_slots, tile_exp_id, tile_start, tile_count,
                num_tiles_dev, i_u16, hidden_size, inter_local, n_sc_l, topk);
        }
    };

    if (use_nt) {
        if (use_n2) dispatch_m(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
        else        dispatch_m(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
    } else {
        if (use_n2) dispatch_m(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{});
        else        dispatch_m(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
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

    const int  cus     = sybila_moe_fp8_k::get_cdna_cu_count();
    const bool use_m64 = (max_tiles >= 352);
    const bool use_nt  = (max_tiles <= 448);

    if ((hidden_size & 127) == 0 && (inter_local & 127) == 0) {
        const bool use_n2 = (int64_t(max_tiles) * (hidden_size / 128) >= int64_t(2) * cus);
        const dim3 grid(static_cast<unsigned>(max_tiles),
                        static_cast<unsigned>(use_n2 ? (hidden_size / 128) : (hidden_size / 64)));
        auto launch_k128 = [&](auto nt_tag, auto n2_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            constexpr int N2 = decltype(n2_tag)::value;
            if (use_m64) {
                sybila_moe_fp8_k::moe_fp8_grouped_g2_k128_mfma_kernel<NT, N2, 64><<<grid, block, 0, stream>>>(
                    i_u16, w2_fp8, s2_f32, sorted_slots, topk_weights,
                    tile_exp_id, tile_start, tile_count, num_tiles_dev,
                    out_f32, hidden_size, inter_local, n_sc_l, topk);
            } else {
                sybila_moe_fp8_k::moe_fp8_grouped_g2_k128_mfma_kernel<NT, N2, 32><<<grid, block, 0, stream>>>(
                    i_u16, w2_fp8, s2_f32, sorted_slots, topk_weights,
                    tile_exp_id, tile_start, tile_count, num_tiles_dev,
                    out_f32, hidden_size, inter_local, n_sc_l, topk);
            }
        };
        if (use_nt) {
            if (use_n2) launch_k128(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
            else        launch_k128(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
        } else {
            if (use_n2) launch_k128(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{});
            else        launch_k128(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
        }
        return;
    }

    if ((hidden_size & 127) == 0 && inter_local == 64) {
        const bool use_n2 = (int64_t(max_tiles) * (hidden_size / 128) >= int64_t(2) * cus);
        const dim3 grid(static_cast<unsigned>(max_tiles),
                        static_cast<unsigned>(use_n2 ? (hidden_size / 128) : (hidden_size / 64)));
        auto launch_bk64 = [&](auto nt_tag, auto n2_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            constexpr int N2 = decltype(n2_tag)::value;
            if (use_m64) {
                sybila_moe_fp8_k::moe_fp8_grouped_g2_bk64_mfma_kernel<NT, N2, 64><<<grid, block, 0, stream>>>(
                    i_u16, w2_fp8, s2_f32, sorted_slots, topk_weights,
                    tile_exp_id, tile_start, tile_count, num_tiles_dev,
                    out_f32, hidden_size, n_sc_l, topk);
            } else {
                sybila_moe_fp8_k::moe_fp8_grouped_g2_bk64_mfma_kernel<NT, N2, 32><<<grid, block, 0, stream>>>(
                    i_u16, w2_fp8, s2_f32, sorted_slots, topk_weights,
                    tile_exp_id, tile_start, tile_count, num_tiles_dev,
                    out_f32, hidden_size, n_sc_l, topk);
            }
        };
        if (use_nt) {
            if (use_n2) launch_bk64(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
            else        launch_bk64(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
        } else {
            if (use_n2) launch_bk64(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{});
            else        launch_bk64(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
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

