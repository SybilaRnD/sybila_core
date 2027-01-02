// sybila_core Architecture Kernel (TURBO V2): Qwen4 Full Attention (GQA hd=256, 64-dim M-RoPE) + Paged QSA Indexer
// Target: AMD Instinct MI250 (gfx90a / CDNA2), Wave64, STRICT IEEE-754 RNE.
// NEVER compile with -ffast-math or -fgpu-flush-denormals-to-zero.
//
// Exact C ABI drop-in matching include/sybila/ops.h.
// Preserves ALL sybila_core correctness & performance invariants:
//   - Q6: 3D Interleaved M-RoPE (mrope_pos_3d) & decode rope_delta_dev in BOTH Full Attn AND QSA Indexer
//   - Q8: Full Softmax NaN guards across ALL GQA decode & prefill kernels
//   - D7: grid.x = num_tokens (or tile_q) cleanly supporting >65535 tokens
//   - 0 VGPR/SGPR spills (0 B private_segment_fixed_size), -Wall -Wextra -Werror clean

#include "sybila/ops.h"
#include "sybila/types.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila_qsa_k {

using Bf16x4  = short    __attribute__((ext_vector_type(4)));
using Fp16x2  = __fp16   __attribute__((ext_vector_type(2)));
using Fp16x4  = __fp16   __attribute__((ext_vector_type(4)));
#if defined(__gfx950__)
using Bf16x8  = __bf16   __attribute__((ext_vector_type(8)));
using Fp16x8  = __fp16   __attribute__((ext_vector_type(8)));
#endif
using Float4  = float    __attribute__((ext_vector_type(4)));
using U32x2   = uint32_t __attribute__((ext_vector_type(2)));
using U32x4   = uint32_t __attribute__((ext_vector_type(4)));

static inline int get_cached_cu_count() {
    static std::atomic<int> cached[64]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) dev = 0;
    int cu = cached[dev].load(std::memory_order_relaxed);
    if (cu <= 0) {
        int attr = 0;
        if (hipDeviceGetAttribute(&attr, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && attr > 0) {
            cu = attr;
        } else {
            cu = 104;
        }
        cached[dev].store(cu, std::memory_order_relaxed);
    }
    return cu;
}

template <bool NT, typename T>
__device__ __forceinline__ T load_kv_opt(const T* p) {
    if constexpr (NT) {
        if constexpr (sizeof(T) == 16) {
            const U32x4 r = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(p));
            return __builtin_bit_cast(T, r);
        } else if constexpr (sizeof(T) == 8) {
            const U32x2 r = __builtin_nontemporal_load(reinterpret_cast<const U32x2*>(p));
            return __builtin_bit_cast(T, r);
        } else {
            return __builtin_nontemporal_load(p);
        }
    } else {
        return *p;
    }
}

__device__ __forceinline__ float hw_exp2(float x) {
    return __builtin_amdgcn_exp2f(x);
}

__device__ __forceinline__ Float4 mfma_bf16_k32_pair(
    Bf16x4 a0, Bf16x4 a1, Bf16x4 b0, Bf16x4 b1, Float4 acc
) {
#if defined(__gfx950__)
    const uint2 ua0 = __builtin_bit_cast(uint2, a0);
    const uint2 ua1 = __builtin_bit_cast(uint2, a1);
    const uint2 ub0 = __builtin_bit_cast(uint2, b0);
    const uint2 ub1 = __builtin_bit_cast(uint2, b1);
    const uint4 ua  = make_uint4(ua0.x, ua0.y, ua1.x, ua1.y);
    const uint4 ub  = make_uint4(ub0.x, ub0.y, ub1.x, ub1.y);
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(
        __builtin_bit_cast(Bf16x8, ua), __builtin_bit_cast(Bf16x8, ub), acc, 0, 0, 0);
#else
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, b0, acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a1, b1, acc, 0, 0, 0);
    return acc;
#endif
}

__device__ __forceinline__ Float4 mfma_f16_k32_pair(
    Fp16x4 a0, Fp16x4 a1, Fp16x4 b0, Fp16x4 b1, Float4 acc
) {
#if defined(__gfx950__)
    const uint2 ua0 = __builtin_bit_cast(uint2, a0);
    const uint2 ua1 = __builtin_bit_cast(uint2, a1);
    const uint2 ub0 = __builtin_bit_cast(uint2, b0);
    const uint2 ub1 = __builtin_bit_cast(uint2, b1);
    const uint4 ua  = make_uint4(ua0.x, ua0.y, ua1.x, ua1.y);
    const uint4 ub  = make_uint4(ub0.x, ub0.y, ub1.x, ub1.y);
    return __builtin_amdgcn_mfma_f32_16x16x32_f16(
        __builtin_bit_cast(Fp16x8, ua), __builtin_bit_cast(Fp16x8, ub), acc, 0, 0, 0);
#else
    acc = __builtin_amdgcn_mfma_f32_16x16x16f16(a0, b0, acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16f16(a1, b1, acc, 0, 0, 0);
    return acc;
#endif
}

// 4-lane DPP 4x4 16-bit register transpose: lane (lane&3) holds 4 consecutive dims of 1 key -> 4 keys of 1 dim.
__device__ __forceinline__ uint2 transpose_4x4_u16_dpp(uint2 u, int k_in4) {
    const uint32_t lo   = u.x;
    const uint32_t hi   = u.y;
    const uint32_t p_lo = __builtin_amdgcn_mov_dpp(lo, 0x0B1, 0xF, 0xF, true);
    const uint32_t p_hi = __builtin_amdgcn_mov_dpp(hi, 0x0B1, 0xF, 0xF, true);
    const bool odd      = (k_in4 & 1) != 0;
    const uint32_t t_a  = odd ? __builtin_amdgcn_perm(lo, p_lo, 0x07060302u)
                              : __builtin_amdgcn_perm(p_lo, lo, 0x05040100u);
    const uint32_t t_b  = odd ? __builtin_amdgcn_perm(hi, p_hi, 0x07060302u)
                              : __builtin_amdgcn_perm(p_hi, hi, 0x05040100u);
    const bool hi2      = (k_in4 & 2) != 0;
    const uint32_t send = hi2 ? t_a : t_b;
    const uint32_t recv = __builtin_amdgcn_mov_dpp(send, 0x04E, 0xF, 0xF, true);
    return hi2 ? make_uint2(recv, t_b) : make_uint2(t_a, recv);
}

constexpr int   kKvBlockSize         = sybila::kKvBlockSize; // 64
constexpr int   kKvNvfp4TokBytes     = 144; // 128 B E2M1 nibbles + 16 B E4M3FN scales
constexpr int   kQsaCompressRatio    = 4;
constexpr int   kQsaGroupsPerKvBlock = kKvBlockSize / kQsaCompressRatio; // 16
constexpr int   kQsaRawRingSlots     = 16;  // >= kMaxSpecK(10) + 1 + 4 = 15 (MTP-rollback safe!)
constexpr float kRmsNormEps          = 1.0e-6f;
constexpr float kAttnScale           = 0.0625f;
constexpr float kLog2E               = 1.4426950408889634f;
constexpr float kAttnScaleLog2E      = kAttnScale * kLog2E;

static_assert(kKvBlockSize % kQsaCompressRatio == 0, "kKvBlockSize must be divisible by 4");
static_assert((kQsaGroupsPerKvBlock & (kQsaGroupsPerKvBlock - 1)) == 0, "kQsaGroupsPerKvBlock pow2");
static_assert(kQsaRawRingSlots >= sybila::kMaxSpecK + 1 + kQsaCompressRatio,
              "kQsaRawRingSlots must exceed max spec verify span + compress ratio");

// ============================================================================
// Core Scalar / Vector / DPP Primitives (gfx90a)
// ============================================================================

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
}

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t packed) {
    return __builtin_bit_cast(float, (packed & 0xFFFFu) << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t packed) {
    return __builtin_bit_cast(float, packed & 0xFFFF0000u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rne(float a, float b) {
    return uint32_t(f32_to_bf16_rne(a)) | (uint32_t(f32_to_bf16_rne(b)) << 16);
}

__device__ __forceinline__ uint32_t finite_f32x2_to_bf16x2_rne(float a, float b) {
    uint32_t ua = __builtin_bit_cast(uint32_t, a);
    uint32_t ub = __builtin_bit_cast(uint32_t, b);
    uint32_t ba = (ua + 0x7FFFu + ((ua >> 16) & 1u)) >> 16;
    uint32_t bb = (ub + 0x7FFFu + ((ub >> 16) & 1u)) & 0xFFFF0000u;
    return ba | bb;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + hw_exp2(-x * kLog2E));
}

__device__ __forceinline__ float readlane_f32(float v, int lane) {
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), lane));
}

__device__ __forceinline__ float row16_sum_dpp(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x0B1, 0xF, 0xF, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x04E, 0xF, 0xF, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xF, 0xF, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xF, 0xF, true));
    return v;
}

__device__ __forceinline__ float row16_max_dpp(float v) {
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x0B1, 0xF, 0xF, true)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x04E, 0xF, 0xF, true)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xF, 0xF, true)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xF, 0xF, true)));
    return v;
}

__device__ __forceinline__ float wave64_sum_dpp(float v) {
    v = row16_sum_dpp(v);
    return (readlane_f32(v, 0) + readlane_f32(v, 16)) + (readlane_f32(v, 32) + readlane_f32(v, 48));
}

__device__ __forceinline__ float wave64_max_dpp(float v) {
    v = row16_max_dpp(v);
    return fmaxf(fmaxf(readlane_f32(v, 0), readlane_f32(v, 16)),
                 fmaxf(readlane_f32(v, 32), readlane_f32(v, 48)));
}

__device__ __forceinline__ float ceil_pow2_ue8m0(float raw_scale) {
    const uint32_t u = __builtin_bit_cast(uint32_t, raw_scale);
    if (u == 0u) return 0.0f;
    return __builtin_bit_cast(float, (u + 0x007FFFFFu) & 0x7F800000u);
}

__device__ __forceinline__ uint32_t f32_to_desc_key(float x) {
    if (!(x == x)) x = -__builtin_inff();
    if (x == 0.0f) x = 0.0f;
    uint32_t u   = __builtin_bit_cast(uint32_t, x);
    uint32_t asc = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return ~asc;
}

// ============================================================================
// Bit-Exact NVFP4 (OCP E2M1 + E4M3FN) Quantize & Ultra-Fast FP16 Unpack
// ============================================================================

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3fn_rne(float x) {
    uint32_t u     = __builtin_bit_cast(uint32_t, x);
    uint32_t sign  = (u >> 24) & 0x80u;
    uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return uint8_t(sign | 0x7Fu);
    if (abs_u >= 0x43E00000u) return uint8_t(sign | 0x7Eu);
    if (abs_u < 0x3C800000u) {
        float scaled = __builtin_bit_cast(float, abs_u) * 512.0f;
        uint32_t m = __builtin_bit_cast(uint32_t, scaled + 8388608.0f) & 0x7FFFFFu;
        if (m >= 8u) return uint8_t(sign | 0x08u);
        return uint8_t(sign | m);
    }
    uint32_t exp_m   = abs_u - 0x3C000000u;
    uint32_t lsb     = (exp_m >> 20) & 1u;
    uint32_t rounded = exp_m + 0x7FFFFu + lsb;
    uint32_t code    = rounded >> 20;
    if (code >= 0x7Eu) code = 0x7Eu;
    return uint8_t(sign | code);
}

__device__ __forceinline__ float fp8_e4m3fn_pos_scale_to_f32(uint32_t sc_u8) {
    const uint32_t mag = sc_u8 & 0x7Fu;
    return (mag < 8u)
        ? (static_cast<float>(mag) * (1.0f / 512.0f))
        : __builtin_bit_cast(float, 0x3C000000u + (mag << 20));
}

// 1-instruction bit-exact positive FP8 E4M3FN scale -> Fp16x2 (both lanes identical).
// Under -fno-fast-math (DEN16=3), v_pk_mul_f16 promotes mag=1..7 subnormals cleanly to normal FP16 [2^-9, 480.0]!
__device__ __forceinline__ Fp16x2 fp8_pos_scale_to_fp16x2(uint32_t sc_u8) {
    const uint32_t h  = (sc_u8 & 0x7Fu) << 7;
    const Fp16x2 raw  = __builtin_bit_cast(Fp16x2, h | (h << 16));
    const Fp16x2 s256 = __builtin_bit_cast(Fp16x2, 0x5C005C00u); // {256.0h, 256.0h}
    return raw * s256;
}

__device__ __forceinline__ uint32_t f32_to_fp4_e2m1_code_rne(float q) {
    const float a = fabsf(q);
    if (a <= 0.25f) return 0u;
    const uint32_t sgn = (q < 0.0f) ? 8u : 0u;
    const uint32_t mag =
        (a < 0.75f)  ? 1u :
        (a <= 1.25f) ? 2u :
        (a < 1.75f)  ? 3u :
        (a <= 2.5f)  ? 4u :
        (a < 3.5f)   ? 5u :
        (a <= 5.0f)  ? 6u : 7u;
    return sgn | mag;
}

__device__ __forceinline__ void kv_quant_pack_nvfp4_64_wave64(
    float x, int lane, uint8_t* __restrict__ dst_data32, uint8_t* __restrict__ dst_scales4
) {
    const float amax    = row16_max_dpp(fabsf(x));
    const float raw_sc  = fminf(fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const uint8_t sc_u8 = f32_to_fp8_e4m3fn_rne(raw_sc);
    const float sc_f32  = fp8_e4m3fn_pos_scale_to_f32(sc_u8);
    const float q       = fminf(fmaxf(x / sc_f32, -6.0f), 6.0f);
    const uint32_t nib  = f32_to_fp4_e2m1_code_rne(q);

    const uint32_t b0   = nib | (uint32_t(__builtin_amdgcn_mov_dpp(int(nib), 0x0B1, 0xF, 0xF, true)) << 4);
    const uint32_t h0   = b0  | (uint32_t(__builtin_amdgcn_mov_dpp(int(b0),  0x04E, 0xF, 0xF, true)) << 8);
    const uint32_t word = h0  | (__shfl_xor(h0, 4, 64) << 16);

    if ((lane & 7) == 0) {
        reinterpret_cast<uint32_t*>(dst_data32)[lane >> 3] = word;
    }
    if ((lane & 15) == 0) {
        dst_scales4[lane >> 4] = sc_u8;
    }
}

__device__ __forceinline__ void nvfp4_unpack4_to_fp16x2(
    uint32_t p4, Fp16x2 sc_h2, Fp16x2& h01, Fp16x2& h23
) {
    constexpr uint32_t kLutLo = 0x3E3C3800u;
    constexpr uint32_t kLutHi = 0x46444240u;

    const uint32_t sel0 = ((p4 & 0x0007u) << 8) | ((p4 & 0x0070u) << 20) | 0x000C000Cu;
    const uint32_t sel1 = ((p4 & 0x0700u)     ) | ((p4 & 0x7000u) << 12) | 0x000C000Cu;
    const uint32_t sgn0 = ((p4 & 0x0008u) << 12) | ((p4 & 0x0080u) << 24);
    const uint32_t sgn1 = ((p4 & 0x0800u) <<  4) | ((p4 & 0x8000u) << 16);

    const uint32_t r0 = __builtin_amdgcn_perm(kLutHi, kLutLo, sel0) | sgn0;
    const uint32_t r1 = __builtin_amdgcn_perm(kLutHi, kLutLo, sel1) | sgn1;

    h01 = __builtin_bit_cast(Fp16x2, r0) * sc_h2;
    h23 = __builtin_bit_cast(Fp16x2, r1) * sc_h2;
}

__device__ __forceinline__ void nvfp4_unpack8_to_fp16x2(
    uint32_t w, Fp16x2 sc_h2, Fp16x2& h01, Fp16x2& h23, Fp16x2& h45, Fp16x2& h67
) {
    constexpr uint32_t kLutLo = 0x3E3C3800u;
    constexpr uint32_t kLutHi = 0x46444240u;

    const uint32_t m_lo = w & 0x07070707u;
    const uint32_t m_hi = (w >> 4) & 0x07070707u;
    const uint32_t s_lo = (w & 0x08080808u) << 4;
    const uint32_t s_hi = w & 0x80808080u;

    const uint32_t b_even = __builtin_amdgcn_perm(kLutHi, kLutLo, m_lo) | s_lo;
    const uint32_t b_odd  = __builtin_amdgcn_perm(kLutHi, kLutLo, m_hi) | s_hi;

    const uint32_t p01 = __builtin_amdgcn_perm(b_odd, b_even, 0x040C000Cu);
    const uint32_t p23 = __builtin_amdgcn_perm(b_odd, b_even, 0x050C010Cu);
    const uint32_t p45 = __builtin_amdgcn_perm(b_odd, b_even, 0x060C020Cu);
    const uint32_t p67 = __builtin_amdgcn_perm(b_odd, b_even, 0x070C030Cu);

    h01 = __builtin_bit_cast(Fp16x2, p01) * sc_h2;
    h23 = __builtin_bit_cast(Fp16x2, p23) * sc_h2;
    h45 = __builtin_bit_cast(Fp16x2, p45) * sc_h2;
    h67 = __builtin_bit_cast(Fp16x2, p67) * sc_h2;
}

// ============================================================================
// Standard 64-dim Partial rotate_half RoPE & Qwen4 3D Interleaved M-RoPE
// ============================================================================
__device__ __forceinline__ float apply_rope64_rotate_half_wave64(
    float x_lane, const float* __restrict__ cos_sin, int64_t pos, int lane
) {
    if (pos < 0) pos = 0;
    const float partner = __shfl_xor(x_lane, 32, 64);
    const int   ri      = lane & 31;
    const float c       = cos_sin[pos * 64 + ri];
    const float s       = cos_sin[pos * 64 + 32 + ri];
    return (lane < 32) ? (x_lane * c - partner * s) : (x_lane * c + partner * s);
}

__device__ __forceinline__ int mrope_dim_selector(int ri) {
    if ((ri % 3) == 1 && ri < 33) return 1; // H (11 pairs)
    if ((ri % 3) == 2 && ri < 30) return 2; // W (10 pairs)
    return 0;                               // T (11 pairs)
}

__device__ __forceinline__ float apply_mrope64_rotate_half_wave64(
    float x_lane, const float* __restrict__ cos_sin,
    const int64_t* __restrict__ mrope_pos_3d, int tok, int lane
) {
    const float partner = __shfl_xor(x_lane, 32, 64);
    const int   ri      = lane & 31;
    const int   dim_sel = mrope_dim_selector(ri);
    int64_t pos_i = mrope_pos_3d[int64_t(tok) * 3 + dim_sel];
    if (pos_i < 0) pos_i = 0;
    const float c = cos_sin[pos_i * 64 + ri];
    const float s = cos_sin[pos_i * 64 + 32 + ri];
    return (lane < 32) ? (x_lane * c - partner * s) : (x_lane * c + partner * s);
}

__device__ __forceinline__ float apply_qsa_q_rope64_wave64(
    float x_lane,
    const float*   __restrict__ cos_sin,
    const int64_t* __restrict__ positions,
    const int64_t* __restrict__ mrope_pos_3d,
    const int64_t* __restrict__ rope_delta_dev,
    int tok, int lane
) {
    if (mrope_pos_3d != nullptr) {
        return apply_mrope64_rotate_half_wave64(x_lane, cos_sin, mrope_pos_3d, tok, lane);
    }
    int64_t rpos = positions[tok];
    if (rope_delta_dev != nullptr) rpos += rope_delta_dev[tok];
    if (rpos < 0) rpos = 0;
    return apply_rope64_rotate_half_wave64(x_lane, cos_sin, rpos, lane);
}

__device__ __forceinline__ float apply_qsa_k_group_rope64_wave64(
    float x_lane,
    const float*   __restrict__ cos_sin,
    const int64_t* __restrict__ positions,
    const int64_t* __restrict__ mrope_pos_3d,
    const int64_t* __restrict__ rope_delta_dev,
    const int32_t* __restrict__ token_to_req_slot,
    int tok, int req, int64_t p0, int lane
) {
    if (mrope_pos_3d != nullptr) {
        if (tok >= 3 && token_to_req_slot[tok - 3] == req && positions[tok - 3] == p0) {
            return apply_mrope64_rotate_half_wave64(x_lane, cos_sin, mrope_pos_3d, tok - 3, lane);
        }
        const float partner = __shfl_xor(x_lane, 32, 64);
        const int   ri      = lane & 31;
        const int   dim_sel = mrope_dim_selector(ri);
        int64_t pos_i = mrope_pos_3d[int64_t(tok) * 3 + dim_sel] - 3;
        if (pos_i < 0) pos_i = 0;
        const float c = cos_sin[pos_i * 64 + ri];
        const float s = cos_sin[pos_i * 64 + 32 + ri];
        return (lane < 32) ? (x_lane * c - partner * s) : (x_lane * c + partner * s);
    }
    int64_t rpos = p0;
    if (rope_delta_dev != nullptr) rpos += rope_delta_dev[tok];
    if (rpos < 0) rpos = 0;
    return apply_rope64_rotate_half_wave64(x_lane, cos_sin, rpos, lane);
}

// ============================================================================
// 1. Fused Q/Gate split + (1+w) RMSNorm + 64-dim M-RoPE/RoPE + Paged KV insert
// ============================================================================
template <bool HAS_MROPE, bool HAS_DELTA, bool KV_NVFP4>
__global__ __launch_bounds__(64, 8)
void attn_qkv_norm_rope_kv_insert_kernel(
    const uint16_t* __restrict__ qkv_bf16,
    int32_t                      qkv_rows,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const float*    __restrict__ cos_sin,
    const int64_t*  __restrict__ positions,
    const int64_t*  __restrict__ mrope_pos_3d,
    const int64_t*  __restrict__ rope_delta_dev,
    const int64_t*  __restrict__ kv_slots,
    void*           __restrict__ k_cache_ptr,
    void*           __restrict__ v_cache_ptr,
    uint16_t*       __restrict__ q_out_bf16,
    uint16_t*       __restrict__ gate_out_bf16,
    int32_t                      q_heads_local,
    int32_t                      kv_heads_local
) {
    const int tok  = blockIdx.x;
    const int bid  = blockIdx.y;
    const int lane = threadIdx.x;
    const int d0   = lane;
    const int d1   = lane + 64;
    const int d2   = lane + 128;
    const int d3   = lane + 192;

    const uint16_t* row = qkv_bf16 + int64_t(tok) * qkv_rows;

    if (bid < q_heads_local) {
        const int hq = bid;
        const uint16_t* q_src = row + hq * 512;
        const uint2*    g_u2  = reinterpret_cast<const uint2*>(row + hq * 512 + 256);

        float x0 = bf16_to_f32(q_src[d0]);
        float x1 = bf16_to_f32(q_src[d1]);
        float x2 = bf16_to_f32(q_src[d2]);
        float x3 = bf16_to_f32(q_src[d3]);
        const uint2 gv = g_u2[lane];

        const float sq      = wave64_sum_dpp(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
        const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + kRmsNormEps);

        x0 = bf16_to_f32(f32_to_bf16_rne(x0 * inv_rms * (1.0f + bf16_to_f32(q_norm_w[d0]))));
        x1 = bf16_to_f32(f32_to_bf16_rne(x1 * inv_rms * (1.0f + bf16_to_f32(q_norm_w[d1]))));
        x2 = bf16_to_f32(f32_to_bf16_rne(x2 * inv_rms * (1.0f + bf16_to_f32(q_norm_w[d2]))));
        x3 = bf16_to_f32(f32_to_bf16_rne(x3 * inv_rms * (1.0f + bf16_to_f32(q_norm_w[d3]))));

        if constexpr (HAS_MROPE) {
            x0 = apply_mrope64_rotate_half_wave64(x0, cos_sin, mrope_pos_3d, tok, lane);
        } else {
            int64_t pos = positions[tok];
            if constexpr (HAS_DELTA) {
                if (rope_delta_dev != nullptr) pos += rope_delta_dev[tok];
            }
            if (pos < 0) pos = 0;
            x0 = apply_rope64_rotate_half_wave64(x0, cos_sin, pos, lane);
        }

        const int64_t out_off = (int64_t(tok) * q_heads_local + hq) * 256;
        q_out_bf16[out_off + d0] = f32_to_bf16_rne(x0);
        q_out_bf16[out_off + d1] = f32_to_bf16_rne(x1);
        q_out_bf16[out_off + d2] = f32_to_bf16_rne(x2);
        q_out_bf16[out_off + d3] = f32_to_bf16_rne(x3);
        reinterpret_cast<uint2*>(gate_out_bf16 + out_off)[lane] = gv;
        return;
    }

    const int64_t slot = kv_slots[tok];
    if (slot < 0) return;

    const int64_t blk = slot / kKvBlockSize;
    const int64_t off = slot % kKvBlockSize;
    const int k_base  = q_heads_local * 512;

    if (bid < q_heads_local + kv_heads_local) {
        const int hkv = bid - q_heads_local;
        const uint16_t* k_src = row + k_base + hkv * 256;

        float x0 = bf16_to_f32(k_src[d0]);
        float x1 = bf16_to_f32(k_src[d1]);
        float x2 = bf16_to_f32(k_src[d2]);
        float x3 = bf16_to_f32(k_src[d3]);

        const float sq      = wave64_sum_dpp(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
        const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + kRmsNormEps);

        x0 = bf16_to_f32(f32_to_bf16_rne(x0 * inv_rms * (1.0f + bf16_to_f32(k_norm_w[d0]))));
        x1 = bf16_to_f32(f32_to_bf16_rne(x1 * inv_rms * (1.0f + bf16_to_f32(k_norm_w[d1]))));
        x2 = bf16_to_f32(f32_to_bf16_rne(x2 * inv_rms * (1.0f + bf16_to_f32(k_norm_w[d2]))));
        x3 = bf16_to_f32(f32_to_bf16_rne(x3 * inv_rms * (1.0f + bf16_to_f32(k_norm_w[d3]))));

        if constexpr (HAS_MROPE) {
            x0 = apply_mrope64_rotate_half_wave64(x0, cos_sin, mrope_pos_3d, tok, lane);
        } else {
            int64_t pos = positions[tok];
            if constexpr (HAS_DELTA) {
                if (rope_delta_dev != nullptr) pos += rope_delta_dev[tok];
            }
            if (pos < 0) pos = 0;
            x0 = apply_rope64_rotate_half_wave64(x0, cos_sin, pos, lane);
        }

        if constexpr (KV_NVFP4) {
            const int64_t tok_byte_off =
                (((blk * kv_heads_local + hkv) * kKvBlockSize) + off) * kKvNvfp4TokBytes;
            uint8_t* dst = static_cast<uint8_t*>(k_cache_ptr) + tok_byte_off;
            kv_quant_pack_nvfp4_64_wave64(bf16_to_f32(f32_to_bf16_rne(x0)), lane, dst + 0,  dst + 128);
            kv_quant_pack_nvfp4_64_wave64(x1,                               lane, dst + 32, dst + 132);
            kv_quant_pack_nvfp4_64_wave64(x2,                               lane, dst + 64, dst + 136);
            kv_quant_pack_nvfp4_64_wave64(x3,                               lane, dst + 96, dst + 140);
        } else {
            uint16_t* k_cache = static_cast<uint16_t*>(k_cache_ptr);
            const int64_t kv_off = (((blk * kv_heads_local + hkv) * kKvBlockSize) + off) * 256;
            k_cache[kv_off + d0] = f32_to_bf16_rne(x0);
            k_cache[kv_off + d1] = f32_to_bf16_rne(x1);
            k_cache[kv_off + d2] = f32_to_bf16_rne(x2);
            k_cache[kv_off + d3] = f32_to_bf16_rne(x3);
        }
    } else {
        const int hkv = bid - q_heads_local - kv_heads_local;
        const uint16_t* v_src = row + k_base + (kv_heads_local + hkv) * 256;

        if constexpr (KV_NVFP4) {
            const int64_t tok_byte_off =
                (((blk * kv_heads_local + hkv) * kKvBlockSize) + off) * kKvNvfp4TokBytes;
            uint8_t* dst = static_cast<uint8_t*>(v_cache_ptr) + tok_byte_off;
            kv_quant_pack_nvfp4_64_wave64(bf16_to_f32(v_src[d0]), lane, dst + 0,  dst + 128);
            kv_quant_pack_nvfp4_64_wave64(bf16_to_f32(v_src[d1]), lane, dst + 32, dst + 132);
            kv_quant_pack_nvfp4_64_wave64(bf16_to_f32(v_src[d2]), lane, dst + 64, dst + 136);
            kv_quant_pack_nvfp4_64_wave64(bf16_to_f32(v_src[d3]), lane, dst + 96, dst + 140);
        } else {
            const int64_t kv_off = (((blk * kv_heads_local + hkv) * kKvBlockSize) + off) * 64 + lane;
            static_cast<uint2*>(v_cache_ptr)[kv_off] = reinterpret_cast<const uint2*>(v_src)[lane];
        }
    }
}

// ============================================================================
// 2. TURBO V3 Decode Paged GQA (4/8-Wave/WG In-LDS Merge + 4/8-Head GQA Sharing +
//    Single-Launch splits==1 Fastpath + Streaming NT_KV slc=1 + 2-Stage Software
//    Pipelined K-then-V Prefetch + Wave-Uniform hw_exp2 + 1-Cycle DPP + Q8 Guard!)
//    - NWAVES=8 (512 thr/CTA, 16.5 KiB LDS via 2-head batched merge!) cuts B=1..4 latency!
//    - NT_KV=true (slc=1) for B<=4 prevents long-ctx KV sweeps from thrashing L2 weights!
// ============================================================================
template <int HQ, int NWAVES, bool SINGLE_PASS, bool IS_SPARSE, bool KV_NVFP4, bool NT_KV>
__global__ __launch_bounds__(NWAVES * 64, (NWAVES == 8 ? 1 : 2))
void attn_paged_gqa_decode_turbo_kernel(
    const uint2*   __restrict__ q_u2,
    const uint2*   __restrict__ gate_u2,
    const void*    __restrict__ k_cache_ptr,
    const void*    __restrict__ v_cache_ptr,
    const int32_t* __restrict__ block_table,
    int32_t                     bt_stride,
    const int32_t* __restrict__ token_to_req_slot,
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ qsa_topk_indices,
    int32_t                     qsa_num_indices,
    float*         __restrict__ split_m,
    float*         __restrict__ split_l,
    float*         __restrict__ split_o,
    uint2*         __restrict__ out_u2,
    int32_t                     q_heads_local,
    int32_t                     kv_heads_local,
    int32_t                     num_splits,
    int32_t                     groups_per_kv
) {
    constexpr int kPipe = 2;

    const int tok  = int(blockIdx.x);
    const int grp  = int(blockIdx.y);
    const int sp   = SINGLE_PASS ? 0 : int(blockIdx.z);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const int hkv       = grp / groups_per_kv;
    const int sub_grp   = grp - hkv * groups_per_kv;
    const int gqa_ratio = q_heads_local / kv_heads_local;
    const int h_local0  = sub_grp * HQ;
    const int hq0       = hkv * gqa_ratio + h_local0;

    const int req_slot       = token_to_req_slot[tok];
    const int64_t max_pos    = positions[tok];
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    const int64_t dense_len  = (max_pos >= 0) ? ((max_pos < max_pos_bt) ? (max_pos + 1) : max_pos_bt) : 0;
    const int32_t* bt_row = (req_slot >= 0) ? (block_table + int64_t(req_slot) * bt_stride) : nullptr;
    const int32_t* topk_r = IS_SPARSE ? (qsa_topk_indices + int64_t(tok) * qsa_num_indices) : nullptr;

    const int32_t total_len   = (req_slot >= 0) ? (IS_SPARSE ? qsa_num_indices : int32_t(dense_len)) : 0;
    const int32_t total_waves = (SINGLE_PASS ? 1 : num_splits) * NWAVES;
    const int32_t w_chunk     = (total_len + total_waves - 1) / total_waves;
    const int32_t w_idx       = sp * NWAVES + wave;
    const int32_t j_start     = w_idx * w_chunk;
    const int32_t j_end       = (j_start + w_chunk < total_len) ? (j_start + w_chunk) : total_len;

    constexpr float kNegInf = -__builtin_inff();

    Fp16x2 qh01[HQ], qh23[HQ];
    float  qscale[HQ];
    float  qf0[HQ], qf1[HQ], qf2[HQ], qf3[HQ];

    if (j_start < j_end) {
        #pragma unroll
        for (int h = 0; h < HQ; ++h) {
            const int hq = hq0 + h;
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            if (h_local0 + h < gqa_ratio && hq < q_heads_local) {
                const uint2 qv = q_u2[(int64_t(tok) * q_heads_local + hq) * 64 + lane];
                r0 = bf16_lo_to_f32(qv.x);
                r1 = bf16_hi_to_f32(qv.x);
                r2 = bf16_lo_to_f32(qv.y);
                r3 = bf16_hi_to_f32(qv.y);
            }
            if constexpr (KV_NVFP4) {
                const float amax = wave64_max_dpp(fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
                const float qs   = (amax > 0.0f && isfinite(amax)) ? ceil_pow2_ue8m0(amax) : 1.0f;
                const float inv  = 1.0f / qs;
                qh01[h]   = __builtin_amdgcn_cvt_pkrtz(r0 * inv, r1 * inv);
                qh23[h]   = __builtin_amdgcn_cvt_pkrtz(r2 * inv, r3 * inv);
                qscale[h] = qs * kAttnScaleLog2E;
            } else {
                qf0[h] = r0 * kAttnScaleLog2E;
                qf1[h] = r1 * kAttnScaleLog2E;
                qf2[h] = r2 * kAttnScaleLog2E;
                qf3[h] = r3 * kAttnScaleLog2E;
            }
        }
    }

    float m_max[HQ], l_sum[HQ];
    float a0[HQ], a1[HQ], a2[HQ], a3[HQ];
    #pragma unroll
    for (int h = 0; h < HQ; ++h) {
        m_max[h] = kNegInf;
        l_sum[h] = 0.0f;
        a0[h] = a1[h] = a2[h] = a3[h] = 0.0f;
    }

    for (int32_t j_blk = j_start; j_blk < j_end; j_blk += 64) {
        const int32_t cnt = (j_end - j_blk < 64) ? (j_end - j_blk) : 64;
        int64_t my_ptok = -1;
        if (lane < cnt) {
            const int64_t pos_kv = IS_SPARSE ? int64_t(topk_r[j_blk + lane]) : int64_t(j_blk + lane);
            if (pos_kv >= 0 && pos_kv <= max_pos) {
                const int64_t lblk = pos_kv >> 6;
                if (lblk < bt_stride) {
                    const int32_t pblk = bt_row[lblk];
                    if (pblk >= 0) {
                        my_ptok = ((int64_t(pblk) * kv_heads_local + hkv) * kKvBlockSize) + (pos_kv & 63);
                    }
                }
            }
        }
        uint64_t vmask = __ballot(my_ptok >= 0);
        if (vmask == 0ULL) continue;
        const uint32_t my_lo = uint32_t(uint64_t(my_ptok));
        const uint32_t my_hi = uint32_t(uint64_t(my_ptok) >> 32);

        auto pop_batch = [&](int lanes_out[kPipe]) -> int {
            int n_u = 0;
            #pragma unroll
            for (int u = 0; u < kPipe; ++u) {
                if (vmask != 0ULL) {
                    const int k = __builtin_ctzll(vmask);
                    vmask &= (vmask - 1ULL);
                    lanes_out[u] = k;
                    n_u = u + 1;
                } else {
                    lanes_out[u] = -1;
                }
            }
            return n_u;
        };

        auto read_pt = [&](int kl) -> int64_t {
            return int64_t(
                uint64_t(__builtin_amdgcn_readlane(int(my_lo), kl)) |
                (uint64_t(__builtin_amdgcn_readlane(int(my_hi), kl)) << 32));
        };

        if constexpr (KV_NVFP4) {
            const uint8_t* k_base = static_cast<const uint8_t*>(k_cache_ptr);
            const uint8_t* v_base = static_cast<const uint8_t*>(v_cache_ptr);

            auto load_nvfp4 = [&](const int lanes_u[kPipe], int n_u,
                                  uint16_t kp[kPipe], uint16_t vp[kPipe],
                                  uint8_t ks[kPipe], uint8_t vs[kPipe]) {
                int64_t boffs[kPipe];
                #pragma unroll
                for (int u = 0; u < kPipe; ++u) {
                    if (u < n_u) {
                        const int64_t boff = read_pt(lanes_u[u]) * kKvNvfp4TokBytes;
                        boffs[u]           = boff;
                        const uint8_t* kt  = k_base + boff;
                        kp[u] = load_kv_opt<NT_KV>(reinterpret_cast<const uint16_t*>(kt) + lane);
                        ks[u] = load_kv_opt<NT_KV>(kt + 128 + (lane >> 2));
                    }
                }
                #pragma unroll
                for (int u = 0; u < kPipe; ++u) {
                    if (u < n_u) {
                        const uint8_t* vt = v_base + boffs[u];
                        vp[u] = load_kv_opt<NT_KV>(reinterpret_cast<const uint16_t*>(vt) + lane);
                        vs[u] = load_kv_opt<NT_KV>(vt + 128 + (lane >> 2));
                    }
                }
            };

            int lanes_cur[kPipe];
            int n_cur = pop_batch(lanes_cur);
            uint16_t kp_c[kPipe], vp_c[kPipe];
            uint8_t  ks_c[kPipe], vs_c[kPipe];
            load_nvfp4(lanes_cur, n_cur, kp_c, vp_c, ks_c, vs_c);

            while (n_cur > 0) {
                int lanes_nxt[kPipe];
                const int n_nxt = pop_batch(lanes_nxt);
                uint16_t kp_n[kPipe], vp_n[kPipe];
                uint8_t  ks_n[kPipe], vs_n[kPipe];
                if (n_nxt > 0) load_nvfp4(lanes_nxt, n_nxt, kp_n, vp_n, ks_n, vs_n);

                #pragma unroll
                for (int u = 0; u < kPipe; ++u) {
                    if (u >= n_cur) break;
                    Fp16x2 kh01, kh23, vh01, vh23;
                    nvfp4_unpack4_to_fp16x2(kp_c[u], fp8_pos_scale_to_fp16x2(ks_c[u]), kh01, kh23);
                    nvfp4_unpack4_to_fp16x2(vp_c[u], fp8_pos_scale_to_fp16x2(vs_c[u]), vh01, vh23);
                    const float v0 = float(vh01[0]), v1 = float(vh01[1]);
                    const float v2 = float(vh23[0]), v3 = float(vh23[1]);

                    #pragma unroll
                    for (int h = 0; h < HQ; ++h) {
                        float dot = __builtin_amdgcn_fdot2(qh01[h], kh01, 0.0f, false);
                        dot       = __builtin_amdgcn_fdot2(qh23[h], kh23, dot, false);
                        const float qk = wave64_sum_dpp(dot) * qscale[h];
                        if (isfinite(qk)) {
                            if (qk > m_max[h]) {
                                const float al = (m_max[h] == kNegInf) ? 0.0f : hw_exp2(m_max[h] - qk);
                                l_sum[h] = fmaf(l_sum[h], al, 1.0f);
                                a0[h]    = fmaf(a0[h], al, v0);
                                a1[h]    = fmaf(a1[h], al, v1);
                                a2[h]    = fmaf(a2[h], al, v2);
                                a3[h]    = fmaf(a3[h], al, v3);
                                m_max[h] = qk;
                            } else {
                                const float p = hw_exp2(qk - m_max[h]);
                                l_sum[h] += p;
                                a0[h]    = fmaf(p, v0, a0[h]);
                                a1[h]    = fmaf(p, v1, a1[h]);
                                a2[h]    = fmaf(p, v2, a2[h]);
                                a3[h]    = fmaf(p, v3, a3[h]);
                            }
                        }
                    }
                }
                n_cur = n_nxt;
                if (n_nxt == 0) break;
                #pragma unroll
                for (int u = 0; u < kPipe; ++u) {
                    kp_c[u] = kp_n[u]; vp_c[u] = vp_n[u];
                    ks_c[u] = ks_n[u]; vs_c[u] = vs_n[u];
                }
            }
        } else {
            const uint2* k_u2 = static_cast<const uint2*>(k_cache_ptr);
            const uint2* v_u2 = static_cast<const uint2*>(v_cache_ptr);

            auto load_bf16 = [&](const int lanes_u[kPipe], int n_u, uint2 kv[kPipe], uint2 vv[kPipe]) {
                int64_t offs[kPipe];
                #pragma unroll
                for (int u = 0; u < kPipe; ++u) {
                    if (u < n_u) {
                        offs[u] = read_pt(lanes_u[u]) * 64 + lane;
                        kv[u]   = load_kv_opt<NT_KV>(k_u2 + offs[u]);
                    }
                }
                #pragma unroll
                for (int u = 0; u < kPipe; ++u) {
                    if (u < n_u) {
                        vv[u] = load_kv_opt<NT_KV>(v_u2 + offs[u]);
                    }
                }
            };

            int lanes_cur[kPipe];
            int n_cur = pop_batch(lanes_cur);
            uint2 kv_c[kPipe], vv_c[kPipe];
            load_bf16(lanes_cur, n_cur, kv_c, vv_c);

            while (n_cur > 0) {
                int lanes_nxt[kPipe];
                const int n_nxt = pop_batch(lanes_nxt);
                uint2 kv_n[kPipe], vv_n[kPipe];
                if (n_nxt > 0) load_bf16(lanes_nxt, n_nxt, kv_n, vv_n);

                #pragma unroll
                for (int u = 0; u < kPipe; ++u) {
                    if (u >= n_cur) break;
                    const float k0 = bf16_lo_to_f32(kv_c[u].x), k1 = bf16_hi_to_f32(kv_c[u].x);
                    const float k2 = bf16_lo_to_f32(kv_c[u].y), k3 = bf16_hi_to_f32(kv_c[u].y);
                    const float v0 = bf16_lo_to_f32(vv_c[u].x), v1 = bf16_hi_to_f32(vv_c[u].x);
                    const float v2 = bf16_lo_to_f32(vv_c[u].y), v3 = bf16_hi_to_f32(vv_c[u].y);

                    #pragma unroll
                    for (int h = 0; h < HQ; ++h) {
                        const float dot = fmaf(qf0[h], k0, fmaf(qf1[h], k1, fmaf(qf2[h], k2, qf3[h] * k3)));
                        const float qk  = wave64_sum_dpp(dot);
                        if (isfinite(qk)) {
                            if (qk > m_max[h]) {
                                const float al = (m_max[h] == kNegInf) ? 0.0f : hw_exp2(m_max[h] - qk);
                                l_sum[h] = fmaf(l_sum[h], al, 1.0f);
                                a0[h]    = fmaf(a0[h], al, v0);
                                a1[h]    = fmaf(a1[h], al, v1);
                                a2[h]    = fmaf(a2[h], al, v2);
                                a3[h]    = fmaf(a3[h], al, v3);
                                m_max[h] = qk;
                            } else {
                                const float p = hw_exp2(qk - m_max[h]);
                                l_sum[h] += p;
                                a0[h]    = fmaf(p, v0, a0[h]);
                                a1[h]    = fmaf(p, v1, a1[h]);
                                a2[h]    = fmaf(p, v2, a2[h]);
                                a3[h]    = fmaf(p, v3, a3[h]);
                            }
                        }
                    }
                }
                n_cur = n_nxt;
                if (n_nxt == 0) break;
                #pragma unroll
                for (int u = 0; u < kPipe; ++u) { kv_c[u] = kv_n[u]; vv_c[u] = vv_n[u]; }
            }
        }
    }

    // Keep merge LDS <= 16.5 KiB for both NWAVES=4 (4 heads/batch) and NWAVES=8 (2 heads/batch)
    constexpr int kMaxB       = (NWAVES == 8) ? 2 : 4;
    constexpr int kMergeBatch = (HQ < kMaxB) ? HQ : kMaxB;
    __shared__ float  s_m[kMergeBatch][NWAVES];
    __shared__ float  s_l[kMergeBatch][NWAVES];
    __shared__ float4 s_o[kMergeBatch][NWAVES][64];

    #pragma unroll
    for (int hb = 0; hb < HQ; hb += kMergeBatch) {
        #pragma unroll
        for (int hi = 0; hi < kMergeBatch; ++hi) {
            const int h = hb + hi;
            if (lane == 0) {
                s_m[hi][wave] = m_max[h];
                s_l[hi][wave] = l_sum[h];
            }
            s_o[hi][wave][lane] = make_float4(a0[h], a1[h], a2[h], a3[h]);
        }
        __syncthreads();

        for (int hi = wave; hi < kMergeBatch; hi += NWAVES) {
            const int h  = hb + hi;
            const int hq = hq0 + h;
            if (h_local0 + h >= gqa_ratio || hq >= q_heads_local) continue;

            float gm = kNegInf;
            #pragma unroll
            for (int w = 0; w < NWAVES; ++w) {
                const float mw = s_m[hi][w];
                const float lw = s_l[hi][w];
                if (lw > 0.0f && isfinite(mw) && mw > gm) gm = mw;
            }

            float gl = 0.0f;
            float4 go = make_float4(0.f, 0.f, 0.f, 0.f);
            if (isfinite(gm)) {
                #pragma unroll
                for (int w = 0; w < NWAVES; ++w) {
                    const float lw = s_l[hi][w];
                    const float mw = s_m[hi][w];
                    if (lw <= 0.0f || !isfinite(mw)) continue;
                    const float wt = isfinite(mw - gm) ? hw_exp2(mw - gm) : 0.0f;
                    gl   = fmaf(lw, wt, gl);
                    const float4 ow = s_o[hi][w][lane];
                    go.x = fmaf(ow.x, wt, go.x);
                    go.y = fmaf(ow.y, wt, go.y);
                    go.z = fmaf(ow.z, wt, go.z);
                    go.w = fmaf(ow.w, wt, go.w);
                }
            }

            if constexpr (SINGLE_PASS) {
                const float inv_l     = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
                const int64_t out_off = (int64_t(tok) * q_heads_local + hq) * 64 + lane;
                const uint2 gv        = gate_u2[out_off];
                const float r0 = (go.x * inv_l) * sigmoid_f32(bf16_lo_to_f32(gv.x));
                const float r1 = (go.y * inv_l) * sigmoid_f32(bf16_hi_to_f32(gv.x));
                const float r2 = (go.z * inv_l) * sigmoid_f32(bf16_lo_to_f32(gv.y));
                const float r3 = (go.w * inv_l) * sigmoid_f32(bf16_hi_to_f32(gv.y));
                out_u2[out_off] = make_uint2(f32x2_to_bf16x2_rne(r0, r1), f32x2_to_bf16x2_rne(r2, r3));
            } else {
                const int64_t sp_idx = (int64_t(tok) * q_heads_local + hq) * num_splits + sp;
                if (lane == 0) {
                    split_m[sp_idx] = gm;
                    split_l[sp_idx] = gl;
                }
                *reinterpret_cast<float4*>(split_o + sp_idx * 256 + lane * 4) = go;
            }
        }
        if (hb + kMergeBatch < HQ) __syncthreads();
    }
}

__global__ __launch_bounds__(256, 4)
void attn_paged_gqa_stage2_reduce_gated_fast_kernel(
    const float*    __restrict__ split_m,
    const float*    __restrict__ split_l,
    const float*    __restrict__ split_o,
    const uint16_t* __restrict__ gate_u16,
    uint16_t*       __restrict__ out_u16,
    int32_t                      q_heads_local,
    int32_t                      num_splits
) {
    constexpr float kNegInf = -__builtin_inff();
    const int tok   = int(blockIdx.x);
    const int hq    = int(blockIdx.y);
    const int d_blk = int(blockIdx.z); // 0..3 -> 64 dims (16 float4s)
    const int tid   = int(threadIdx.x);
    const int wave  = tid >> 6;
    const int lane  = tid & 63;

    const int64_t base = (int64_t(tok) * q_heads_local + hq) * num_splits;

    __shared__ float s_w[256];
    __shared__ float s_rm[4];
    __shared__ float s_rl[4];
    __shared__ float s_o[16][65];

    const bool  in_s = (tid < num_splits);
    const float ms   = in_s ? split_m[base + tid] : kNegInf;
    const float ls   = in_s ? split_l[base + tid] : 0.0f;
    const bool  ok_s = in_s && (ls > 0.0f) && isfinite(ms);

    const float w_max = wave64_max_dpp(ok_s ? ms : kNegInf);
    if (lane == 0) s_rm[wave] = w_max;
    __syncthreads();

    const float m_max = fmaxf(fmaxf(s_rm[0], s_rm[1]), fmaxf(s_rm[2], s_rm[3]));
    const float my_w  = (ok_s && isfinite(m_max) && isfinite(ms - m_max)) ? hw_exp2(ms - m_max) : 0.0f;
    s_w[tid] = my_w;

    const float w_l = wave64_sum_dpp(ok_s ? (ls * my_w) : 0.0f);
    if (lane == 0) s_rl[wave] = w_l;
    __syncthreads();

    const float l_tot = (s_rl[0] + s_rl[1]) + (s_rl[2] + s_rl[3]);

    const int sg = tid >> 4; // 0..15 (16 splits in parallel!)
    const int sd = tid & 15; // 0..15 (16 float4s = 64 dims!)
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (l_tot > 0.0f && isfinite(l_tot)) {
        const float4* o_f4 = reinterpret_cast<const float4*>(split_o + base * 256) + d_blk * 16 + sd;
        for (int s = sg; s < num_splits; s += 16) {
            const float w = s_w[s];
            if (w > 0.0f) {
                const float4 os = o_f4[int64_t(s) * 64];
                o0 = fmaf(os.x, w, o0);
                o1 = fmaf(os.y, w, o1);
                o2 = fmaf(os.z, w, o2);
                o3 = fmaf(os.w, w, o3);
            }
        }
    }
    const int c = sd * 4;
    s_o[sg][c + 0] = o0;
    s_o[sg][c + 1] = o1;
    s_o[sg][c + 2] = o2;
    s_o[sg][c + 3] = o3;
    __syncthreads();

    if (tid < 64) {
        const float tot = ((s_o[0][tid] + s_o[1][tid]) + (s_o[2][tid] + s_o[3][tid]))
                        + ((s_o[4][tid] + s_o[5][tid]) + (s_o[6][tid] + s_o[7][tid]))
                        + ((s_o[8][tid] + s_o[9][tid]) + (s_o[10][tid] + s_o[11][tid]))
                        + ((s_o[12][tid] + s_o[13][tid]) + (s_o[14][tid] + s_o[15][tid]));
        const float inv_l     = (l_tot > 0.0f && isfinite(l_tot)) ? (1.0f / l_tot) : 0.0f;
        const int64_t out_off = (int64_t(tok) * q_heads_local + hq) * 256 + d_blk * 64 + tid;
        const float g         = bf16_to_f32(gate_u16[out_off]);
        out_u16[out_off]      = f32_to_bf16_rne((tot * inv_l) * sigmoid_f32(g));
    }
}

__global__ __launch_bounds__(64, 8)
void attn_paged_gqa_stage2_reduce_gated_kernel(
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    const uint2* __restrict__ gate_u2,
    uint2*       __restrict__ out_u2,
    int32_t                   q_heads_local,
    int32_t                   num_splits
) {
    const int tok  = blockIdx.x;
    const int hq   = blockIdx.y;
    const int lane = threadIdx.x;

    const int64_t base = (int64_t(tok) * q_heads_local + hq) * num_splits;
    constexpr float kNegInf = -__builtin_inff();

    float m_max = kNegInf;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = split_m[base + s];
        const float ls = split_l[base + s];
        if (ls > 0.0f && isfinite(ms) && ms > m_max) m_max = ms;
    }

    float l_tot = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (isfinite(m_max)) {
        for (int s = 0; s < num_splits; ++s) {
            const float ls = split_l[base + s];
            const float ms = split_m[base + s];
            if (ls <= 0.0f || !isfinite(ms)) continue;
            const float w = isfinite(ms - m_max) ? hw_exp2(ms - m_max) : 0.0f;
            l_tot = fmaf(ls, w, l_tot);
            const float4 os = *reinterpret_cast<const float4*>(split_o + (base + s) * 256 + lane * 4);
            o0 = fmaf(os.x, w, o0);
            o1 = fmaf(os.y, w, o1);
            o2 = fmaf(os.z, w, o2);
            o3 = fmaf(os.w, w, o3);
        }
    }

    const float inv_l     = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const int64_t out_off = (int64_t(tok) * q_heads_local + hq) * 64 + lane;
    const uint2 gv = gate_u2[out_off];
    const float r0 = (o0 * inv_l) * sigmoid_f32(bf16_lo_to_f32(gv.x));
    const float r1 = (o1 * inv_l) * sigmoid_f32(bf16_hi_to_f32(gv.x));
    const float r2 = (o2 * inv_l) * sigmoid_f32(bf16_lo_to_f32(gv.y));
    const float r3 = (o3 * inv_l) * sigmoid_f32(bf16_hi_to_f32(gv.y));
    out_u2[out_off] = make_uint2(f32x2_to_bf16x2_rne(r0, r1), f32x2_to_bf16x2_rne(r2, r3));
}

// ============================================================================
// 3. Paged QSA Indexer (Wave-Local 6-Barrier Sort + 10-Bit Compacting Radix Select!)
// ============================================================================

__device__ __forceinline__ uint32_t bin10_fine(uint32_t k) {
    // Strictly monotone 1024-bin map over ALL uint32 desc_keys:
    // Covers finite sc in [2^-14, 2^17] with 32 bins/octave (5 exp + 5 mantissa bits = ~2.2% width!),
    // preventing cut-bin overflow even at 232K..1M context!
    if (k < 0x37840000u) return 0u;
    if (k >= 0x477C0000u) return 1023u;
    return (k - 0x37800000u) >> 18;
}

__device__ __forceinline__ uint32_t bin8_qsa(uint32_t k) {
    // Strictly monotone 256-bin map over ALL uint32 desc_keys:
    // 16 bins/octave (~4.4% width!) over [2^-7, 2^9] = [0.0078125, 512.0]!
    if (k < 0x3C080000u) return 0u;
    if (k < 0x43F80000u) return (k - 0x3C000000u) >> 19; // 1..254
    return 255u;
}

__device__ __forceinline__ bool score_gt(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ((ia >= 0 && ib >= 0) ? (ia < ib) : (ia >= 0)));
}

// Wave-local 6-barrier exact descending/ascending bitonic sort of 512 elements (4 waves x 128 elems/wave)!
template <bool DESC>
__device__ __forceinline__ void bitonic_sort_512_fast(float* s_val, int32_t* s_idx, int tid) {
    #pragma unroll
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int low_mask = j - 1;
            const int i        = ((tid & ~low_mask) << 1) | (tid & low_mask);
            const int ixj      = i | j;
            const bool desc    = DESC ? ((i & k) == 0) : ((i & k) != 0);
            const float va     = s_val[i], vb = s_val[ixj];
            const int32_t ia   = s_idx[i], ib = s_idx[ixj];
            const bool a_gt_b  = score_gt(va, ia, vb, ib);
            const bool do_swap = desc ? (!a_gt_b && !(va == vb && ia == ib)) : a_gt_b;
            if (do_swap) {
                s_val[i] = vb; s_val[ixj] = va;
                s_idx[i] = ib; s_idx[ixj] = ia;
            }
            if (j >= 128) {
                __syncthreads();
            } else {
                asm volatile("" ::: "memory");
            }
        }
        if (k == 128 || k == 256) __syncthreads();
    }
    __syncthreads();
}

__device__ __forceinline__ void bitonic_sort_512_desc_fast(float* s_val, int32_t* s_idx, int tid) {
    bitonic_sort_512_fast<true>(s_val, s_idx, tid);
}

// 0-barrier single-wave (tid < 64) exact 128-element bitonic sort (DESC or ASC)!
template <bool DESC>
__device__ __forceinline__ void bitonic_sort_128_wave0(float* s_val, int32_t* s_idx, int tid) {
    if (tid < 64) {
        #pragma unroll
        for (int k = 2; k <= 128; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int lm   = j - 1;
                const int i    = ((tid & ~lm) << 1) | (tid & lm);
                const int ixj  = i | j;
                const bool dsc = DESC ? ((i & k) == 0) : ((i & k) != 0);
                const float va = s_val[i], vb = s_val[ixj];
                const int32_t ia = s_idx[i], ib = s_idx[ixj];
                const bool agb = score_gt(va, ia, vb, ib);
                if (dsc ? (!agb && !(va == vb && ia == ib)) : agb) {
                    s_val[i] = vb; s_val[ixj] = va;
                    s_idx[i] = ib; s_idx[ixj] = ia;
                }
                asm volatile("" ::: "memory");
            }
        }
    }
    __syncthreads();
}

// Exact 6-to-10 barrier Batcher Half-Merge: merges cur_cnt (1..512) unsorted candidates at [512..512+cur_cnt-1]
// into ALREADY-SORTED descending [0..511], leaving exact Top-512 SORTED descending in [0..511]!
__device__ __forceinline__ void batcher_merge_sorted512_desc(
    float* s_val, int32_t* s_idx, int32_t cur_cnt, int tid
) {
    constexpr float kNegInf = -__builtin_inff();
    if (cur_cnt <= 128) {
        // Move [512..512+cur_cnt-1] into disjoint tail [896..896+cur_cnt-1], fill [512..895] & tail with -inf!
        const float   cv = (tid < cur_cnt) ? s_val[512 + tid] : kNegInf;
        const int32_t ci = (tid < cur_cnt) ? s_idx[512 + tid] : -1;
        __syncthreads();
        s_val[512 + tid] = kNegInf; s_idx[512 + tid] = -1;
        if (tid < 128) {
            s_val[768 + tid] = kNegInf; s_idx[768 + tid] = -1;
            s_val[896 + tid] = cv;      s_idx[896 + tid] = ci;
        }
        __syncthreads();
        bitonic_sort_128_wave0<false>(s_val + 896, s_idx + 896, tid);
    } else {
        for (int i = cur_cnt + tid; i < 512; i += 256) { s_val[512 + i] = kNegInf; s_idx[512 + i] = -1; }
        __syncthreads();
        bitonic_sort_512_fast<false>(s_val + 512, s_idx + 512, tid);
    }

    // Half-cleaner stage j=512: keep exact top-512 elements in [0..511] (now a bitonic-512 sequence!)
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int i = tid + p * 256;
        const float   va = s_val[i],       vb = s_val[i + 512];
        const int32_t ia = s_idx[i],       ib = s_idx[i + 512];
        if (score_gt(vb, ib, va, ia)) {
            s_val[i] = vb; s_idx[i] = ib;
        }
    }
    __syncthreads();

    // Bitonic-512 descending merge on [0..511]: ONLY 2 cross-wave barriers (j=256, j=128) + wave-local j=64..1!
    for (int j = 256; j > 0; j >>= 1) {
        const int lm  = j - 1;
        const int i   = ((tid & ~lm) << 1) | (tid & lm);
        const int ixj = i | j;
        const float   va = s_val[i], vb = s_val[ixj];
        const int32_t ia = s_idx[i], ib = s_idx[ixj];
        if (score_gt(vb, ib, va, ia)) {
            s_val[i] = vb; s_val[ixj] = va;
            s_idx[i] = ib; s_idx[ixj] = ia;
        }
        if (j >= 128) {
            __syncthreads();
        } else {
            asm volatile("" ::: "memory");
        }
    }
    __syncthreads();
}

// Ultra-fast 10-bit (1024-bin) Pass 0 + Cut-Bin Compaction exact Top-512 in LDS!
// For non-negative QSA scores (bit 31 of desc_key == 0 always), bits 30..21 narrow N<=2560 items
// to ~10-60 cut-bin candidates in ONE scan! Only those ~10-60 candidates are refined (vs rescanning N 3 more times!).
// Guarantees exact Top-512 with exact minimum placed at out[511].
__device__ __forceinline__ void lds_radix_select_top512_fast(
    const float*   in_val,
    const int32_t* in_idx,
    int32_t        N,
    float*         out_val,
    int32_t*       out_idx,
    int32_t*       s_hist1024, // 1024 ints (4 KiB)
    float*         s_cut_v,    // 512 floats (2 KiB)
    int32_t*       s_cut_i,    // 512 ints   (2 KiB)
    int32_t*       s_meta,     // 8 ints
    int32_t*       s_wsum,     // 4 ints
    int            tid
) {
    const int wave = tid >> 6;
    const int lane = tid & 63;
    constexpr float kNegInf = -__builtin_inff();

    if (N <= 512) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int i = tid + p * 256;
            out_val[i] = (i < N) ? in_val[i] : kNegInf;
            out_idx[i] = (i < N) ? in_idx[i] : -1;
        }
        __syncthreads();
    } else {
        // ---- Pass 0: 10-bit (1024 bins) on top bits 31..22 (handles ALL FP32 incl. -inf cleanly!) ----
        // Note: QSA scores >= 0 use bins 0..511; for even finer resolution on sc>=0, check if all scores >=0:
        // Use 10-bit bits 30..21 when sign==0 (desc_key < 0x80000000), clamped to 1023 for negative/-inf!
        s_hist1024[tid]       = 0;
        s_hist1024[tid + 256] = 0;
        s_hist1024[tid + 512] = 0;
        s_hist1024[tid + 768] = 0;
        if (tid == 0) { s_meta[0] = 0; s_meta[3] = 0; s_meta[4] = 0; } // emitted, cut_cnt, cut_overflow
        __syncthreads();

        auto bin10 = [](uint32_t k) -> uint32_t { return bin10_fine(k); };

        for (int i = tid; i < N; i += 256) {
            if (in_idx[i] >= 0) {
                atomicAdd(&s_hist1024[bin10(f32_to_desc_key(in_val[i]))], 1);
            }
        }
        __syncthreads();

        // 1024-bin prefix sum across 256 threads (4 bins/thread!)
        const int32_t b0 = s_hist1024[4 * tid + 0];
        const int32_t b1 = s_hist1024[4 * tid + 1];
        const int32_t b2 = s_hist1024[4 * tid + 2];
        const int32_t b3 = s_hist1024[4 * tid + 3];
        const int32_t s4 = b0 + b1 + b2 + b3;
        int32_t inc = s4;
        #pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
            int32_t x = __shfl_up(inc, d, 64);
            if (lane >= d) inc += x;
        }
        if (lane == 63) s_wsum[wave] = inc;
        if (tid == 0) { s_meta[1] = 1024; s_meta[2] = 0; }
        __syncthreads();

        int32_t bw = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) if (w < wave) bw += s_wsum[w];
        const int32_t excl = bw + inc - s4;
        const int32_t incl = bw + inc;
        if (excl < 512 && incl >= 512) {
            if      (excl + b0 >= 512)           { s_meta[1] = 4 * tid + 0; s_meta[2] = excl; }
            else if (excl + b0 + b1 >= 512)      { s_meta[1] = 4 * tid + 1; s_meta[2] = excl + b0; }
            else if (excl + b0 + b1 + b2 >= 512) { s_meta[1] = 4 * tid + 2; s_meta[2] = excl + b0 + b1; }
            else                                 { s_meta[1] = 4 * tid + 3; s_meta[2] = excl + b0 + b1 + b2; }
        }
        __syncthreads();

        const uint32_t cbin0 = uint32_t(s_meta[1]);
        const int32_t  ab0   = s_meta[2];

        // Emit `bin < cbin0` directly into out_val/out_idx AND compact `bin == cbin0` into s_cut_v/s_cut_i!
        for (int i = tid; i < N; i += 256) {
            bool is_ab = false, is_cu = false;
            if (in_idx[i] >= 0) {
                const uint32_t b = bin10(f32_to_desc_key(in_val[i]));
                is_ab = (b < cbin0);
                is_cu = (b == cbin0);
            }
            const uint64_t am = __ballot(is_ab);
            if (am) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&s_meta[0], __popcll(am));
                base = __shfl(base, 0, 64);
                if (is_ab) {
                    const int slot = base + __popcll(am & ((1ULL << lane) - 1ULL));
                    out_val[slot] = in_val[i];
                    out_idx[slot] = in_idx[i];
                }
            }
            const uint64_t cm = __ballot(is_cu);
            if (cm) {
                const int ccnt = __popcll(cm);
                int base = 0;
                if (lane == 0) base = atomicAdd(&s_meta[3], ccnt);
                base = __shfl(base, 0, 64);
                if (base + ccnt <= 512) {
                    if (is_cu) {
                        const int slot = base + __popcll(cm & ((1ULL << lane) - 1ULL));
                        s_cut_v[slot] = in_val[i];
                        s_cut_i[slot] = in_idx[i];
                    }
                } else if (lane == 0) {
                    s_meta[4] = 1; // cut-bin overflow > 512
                }
            }
        }
        __syncthreads();

        if (cbin0 >= 1024u) {
            const int32_t em = s_meta[0];
            for (int i = em + tid; i < 512; i += 256) { out_val[i] = kNegInf; out_idx[i] = -1; }
            __syncthreads();
        } else {
            const int32_t needed0 = 512 - ab0;
            const int32_t ccnt0   = s_meta[3];
            const bool    use_cut = (s_meta[4] == 0);

            if (needed0 > 0) {
                if (use_cut && ccnt0 <= needed0) {
                    for (int i = tid; i < ccnt0; i += 256) {
                        out_val[ab0 + i] = s_cut_v[i];
                        out_idx[ab0 + i] = s_cut_i[i];
                    }
                    __syncthreads();
                } else if (use_cut && ccnt0 <= 512) {
                    // FAST PATH (99.9%): pad s_cut to 512 and run 6-barrier wave-local sort -> take top `needed0`!
                    // Wait: if ccnt0 <= 128, ONLY 1 wave (64 lanes) needs to sort s_cut[0..127] with ZERO barriers!
                    for (int i = ccnt0 + tid; i < 512; i += 256) { s_cut_v[i] = kNegInf; s_cut_i[i] = -1; }
                    __syncthreads();
                    if (ccnt0 <= 128) {
                        // Single-wave 128-element bitonic sort -> ZERO __syncthreads()!
                        if (tid < 64) {
                            #pragma unroll
                            for (int k = 2; k <= 128; k <<= 1) {
                                for (int j = k >> 1; j > 0; j >>= 1) {
                                    const int lm   = j - 1;
                                    const int i    = ((tid & ~lm) << 1) | (tid & lm);
                                    const int ixj  = i | j;
                                    const bool dsc = ((i & k) == 0);
                                    const float va = s_cut_v[i], vb = s_cut_v[ixj];
                                    const int32_t ia = s_cut_i[i], ib = s_cut_i[ixj];
                                    const bool agb = score_gt(va, ia, vb, ib);
                                    if (dsc ? (!agb && !(va == vb && ia == ib)) : agb) {
                                        s_cut_v[i] = vb; s_cut_v[ixj] = va;
                                        s_cut_i[i] = ib; s_cut_i[ixj] = ia;
                                    }
                                    asm volatile("" ::: "memory");
                                }
                            }
                        }
                        __syncthreads();
                    } else {
                        bitonic_sort_512_desc_fast(s_cut_v, s_cut_i, tid);
                    }
                    for (int i = tid; i < needed0; i += 256) {
                        out_val[ab0 + i] = s_cut_v[i];
                        out_idx[ab0 + i] = s_cut_i[i];
                    }
                    __syncthreads();
                } else {
                    // Rare overflow (>512 items fell in one 10-bit bin, e.g., adversarial ties!):
                    // Exact 4-pass 8-bit radix select over in_val/in_idx filtered by bin10 == cbin0!
                    uint32_t prefix = 0u;
                    uint32_t pmask  = 0u;
                    int32_t  needed = needed0;
                    const int shifts[4]     = {24, 16, 8, 0};
                    const int start_pass    = 0;

                    for (int pass = start_pass; pass < 4; ++pass) {
                        const int sh = shifts[pass];
                        s_hist1024[tid] = 0;
                        __syncthreads();
                        for (int i = tid; i < N; i += 256) {
                            if (in_idx[i] >= 0) {
                                const uint32_t k = f32_to_desc_key(in_val[i]);
                                if (bin10(k) == cbin0 && (k & pmask) == prefix) {
                                    atomicAdd(&s_hist1024[(k >> sh) & 0xFFu], 1);
                                }
                            }
                        }
                        __syncthreads();
                        const int32_t cnt = s_hist1024[tid];
                        int32_t inc2 = cnt;
                        #pragma unroll
                        for (int d = 1; d < 64; d <<= 1) {
                            int32_t x = __shfl_up(inc2, d, 64);
                            if (lane >= d) inc2 += x;
                        }
                        if (lane == 63) s_wsum[wave] = inc2;
                        __syncthreads();
                        int32_t bw2 = 0;
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) if (w < wave) bw2 += s_wsum[w];
                        const int32_t ex2 = bw2 + inc2 - cnt;
                        const int32_t in2 = bw2 + inc2;
                        if (ex2 < needed && in2 >= needed) { s_meta[1] = tid; s_meta[2] = ex2; }
                        __syncthreads();
                        const uint32_t cb  = uint32_t(s_meta[1]);
                        const int32_t  ab2 = s_meta[2];
                        if (ab2 > 0) {
                            for (int i = tid; i < N; i += 256) {
                                bool hit = false;
                                if (in_idx[i] >= 0) {
                                    const uint32_t k = f32_to_desc_key(in_val[i]);
                                    hit = (bin10(k) == cbin0) && ((k & pmask) == prefix) && (((k >> sh) & 0xFFu) < cb);
                                }
                                const uint64_t m = __ballot(hit);
                                if (m) {
                                    int base = 0;
                                    if (lane == 0) base = atomicAdd(&s_meta[0], __popcll(m));
                                    base = __shfl(base, 0, 64);
                                    if (hit) {
                                        const int slot = base + __popcll(m & ((1ULL << lane) - 1ULL));
                                        if (slot < 512) { out_val[slot] = in_val[i]; out_idx[slot] = in_idx[i]; }
                                    }
                                }
                            }
                        }
                        __syncthreads();
                        prefix |= (cb << sh);
                        pmask  |= (0xFFu << sh);
                        needed -= ab2;
                        if (needed <= 0) break;
                    }
                    if (needed > 0) {
                        uint32_t iprefix = 0u, ipmask = 0u;
                        int32_t  ineed   = needed;
                        for (int ipass = 0; ipass < 4; ++ipass) {
                            const int ishift = 24 - ipass * 8;
                            s_hist1024[tid] = 0;
                            __syncthreads();
                            for (int i = tid; i < N; i += 256) {
                                if (in_idx[i] >= 0 && f32_to_desc_key(in_val[i]) == prefix) {
                                    const uint32_t gi = uint32_t(in_idx[i]);
                                    if ((gi & ipmask) == iprefix) atomicAdd(&s_hist1024[(gi >> ishift) & 0xFFu], 1);
                                }
                            }
                            __syncthreads();
                            const int32_t cnt = s_hist1024[tid];
                            int32_t inc2 = cnt;
                            #pragma unroll
                            for (int d = 1; d < 64; d <<= 1) {
                                int32_t x = __shfl_up(inc2, d, 64);
                                if (lane >= d) inc2 += x;
                            }
                            if (lane == 63) s_wsum[wave] = inc2;
                            __syncthreads();
                            int32_t bw2 = 0;
                            #pragma unroll
                            for (int w = 0; w < 4; ++w) if (w < wave) bw2 += s_wsum[w];
                            const int32_t ex2 = bw2 + inc2 - cnt;
                            const int32_t in2 = bw2 + inc2;
                            if (ex2 < ineed && in2 >= ineed) { s_meta[1] = tid; s_meta[2] = ex2; }
                            __syncthreads();
                            const uint32_t cb  = uint32_t(s_meta[1]);
                            const int32_t  ab2 = s_meta[2];
                            if (ab2 > 0) {
                                for (int i = tid; i < N; i += 256) {
                                    bool hit = false;
                                    if (in_idx[i] >= 0 && f32_to_desc_key(in_val[i]) == prefix) {
                                        const uint32_t gi = uint32_t(in_idx[i]);
                                        hit = ((gi & ipmask) == iprefix) && (((gi >> ishift) & 0xFFu) < cb);
                                    }
                                    const uint64_t m = __ballot(hit);
                                    if (m) {
                                        int base = 0;
                                        if (lane == 0) base = atomicAdd(&s_meta[0], __popcll(m));
                                        base = __shfl(base, 0, 64);
                                        if (hit) {
                                            const int slot = base + __popcll(m & ((1ULL << lane) - 1ULL));
                                            if (slot < 512) { out_val[slot] = in_val[i]; out_idx[slot] = in_idx[i]; }
                                        }
                                    }
                                }
                            }
                            __syncthreads();
                            iprefix |= (cb << ishift);
                            ipmask  |= (0xFFu << ishift);
                            ineed   -= ab2;
                            if (ineed <= 0) break;
                        }
                        if (ineed > 0) {
                            for (int i = tid; i < N; i += 256) {
                                const bool hit = (in_idx[i] >= 0) && (f32_to_desc_key(in_val[i]) == prefix) &&
                                                 (uint32_t(in_idx[i]) == iprefix);
                                const uint64_t m = __ballot(hit);
                                if (m) {
                                    int base = 0;
                                    if (lane == 0) base = atomicAdd(&s_meta[0], __popcll(m));
                                    base = __shfl(base, 0, 64);
                                    if (hit) {
                                        const int slot = base + __popcll(m & ((1ULL << lane) - 1ULL));
                                        if (slot < 512) { out_val[slot] = in_val[i]; out_idx[slot] = in_idx[i]; }
                                    }
                                }
                            }
                            __syncthreads();
                        }
                    }
                }
            }
        }
    }

    // Place exact minimum at out[511] (1 barrier, 0 sorts!)
    float   mv = out_val[tid];
    int32_t mi = out_idx[tid];
    int32_t mp = tid;
    {
        const float   v2 = out_val[tid + 256];
        const int32_t i2 = out_idx[tid + 256];
        if (score_gt(mv, mi, v2, i2)) { mv = v2; mi = i2; mp = tid + 256; }
    }
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        const float   ov = __shfl_xor(mv, off, 64);
        const int32_t oi = __shfl_xor(mi, off, 64);
        const int32_t op = __shfl_xor(mp, off, 64);
        if (score_gt(mv, mi, ov, oi)) { mv = ov; mi = oi; mp = op; }
    }
    if (lane == 0) {
        reinterpret_cast<float*>(s_hist1024)[wave] = mv;
        s_hist1024[4 + wave] = mi;
        s_hist1024[8 + wave] = mp;
    }
    __syncthreads();
    if (tid == 0) {
        float   gv = reinterpret_cast<float*>(s_hist1024)[0];
        int32_t gi = s_hist1024[4];
        int32_t gp = s_hist1024[8];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            const float   wv = reinterpret_cast<float*>(s_hist1024)[w];
            const int32_t wi = s_hist1024[4 + w];
            const int32_t wp = s_hist1024[8 + w];
            if (score_gt(gv, gi, wv, wi)) { gv = wv; gi = wi; gp = wp; }
        }
        if (gp != 511) {
            const float   tv = out_val[511];
            const int32_t ti = out_idx[511];
            out_val[511] = gv; out_idx[511] = gi;
            out_val[gp]  = tv; out_idx[gp]  = ti;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ const uint16_t* qsa_fetch_raw_k_ptr(
    const uint16_t* __restrict__ qk_idx_bf16,
    const int64_t*  __restrict__ positions,
    const int32_t*  __restrict__ token_to_req_slot,
    const uint16_t* __restrict__ ring_req,
    int tok, int req, int64_t p0, int u
) {
    const int delta = 3 - u;
    const int t_cand = tok - delta;
    const int64_t target_pos = p0 + u;
    if (t_cand >= 0 &&
        token_to_req_slot[t_cand] == req &&
        positions[t_cand] == target_pos) {
        return qk_idx_bf16 + int64_t(t_cand) * 640 + 512;
    }
    return ring_req + (target_pos & (kQsaRawRingSlots - 1)) * 128;
}

__global__ __launch_bounds__(64, 8)
void qsa_paged_compress_groups_kernel(
    const uint16_t* __restrict__ qk_idx_bf16,
    const uint16_t* __restrict__ k_norm_w,
    const float*    __restrict__ cos_sin,
    const int64_t*  __restrict__ positions,
    const int64_t*  __restrict__ mrope_pos_3d,
    const int64_t*  __restrict__ rope_delta_dev,
    const int32_t*  __restrict__ token_to_req_slot,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const uint16_t* __restrict__ k_raw_ring,
    uint16_t*       __restrict__ k_comp_paged
) {
    const int tok  = blockIdx.x;
    const int lane = threadIdx.x;
    const int64_t pos = positions[tok];
    if (pos < 0 || (pos & 3) != 3) return;

    const int req = token_to_req_slot[tok];
    if (req < 0) return;

    const int64_t g        = pos >> 2;
    const int64_t blk_idx  = g / kQsaGroupsPerKvBlock;
    const int64_t g_in_blk = g & (kQsaGroupsPerKvBlock - 1);
    if (blk_idx < 0 || blk_idx >= bt_stride) return;

    const int32_t phys_blk = block_table[int64_t(req) * bt_stride + blk_idx];
    if (phys_blk < 0) return;

    const int64_t p0 = g << 2;
    const uint16_t* ring_req = k_raw_ring + int64_t(req) * kQsaRawRingSlots * 128;

    const uint16_t* r0 = qsa_fetch_raw_k_ptr(qk_idx_bf16, positions, token_to_req_slot, ring_req, tok, req, p0, 0);
    const uint16_t* r1 = qsa_fetch_raw_k_ptr(qk_idx_bf16, positions, token_to_req_slot, ring_req, tok, req, p0, 1);
    const uint16_t* r2 = qsa_fetch_raw_k_ptr(qk_idx_bf16, positions, token_to_req_slot, ring_req, tok, req, p0, 2);
    const uint16_t* r3 = qk_idx_bf16 + int64_t(tok) * 640 + 512;

    const int d0 = lane;
    const int d1 = lane + 64;

    float m0 = 0.25f * (bf16_to_f32(r0[d0]) + bf16_to_f32(r1[d0]) +
                        bf16_to_f32(r2[d0]) + bf16_to_f32(r3[d0]));
    float m1 = 0.25f * (bf16_to_f32(r0[d1]) + bf16_to_f32(r1[d1]) +
                        bf16_to_f32(r2[d1]) + bf16_to_f32(r3[d1]));
    m0 = bf16_to_f32(f32_to_bf16_rne(m0));
    m1 = bf16_to_f32(f32_to_bf16_rne(m1));

    const float sq      = wave64_sum_dpp(m0 * m0 + m1 * m1);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + kRmsNormEps);

    const uint16_t b0 = f32_to_bf16_rne(m0 * inv_rms * (1.0f + bf16_to_f32(k_norm_w[d0])));
    const uint16_t b1 = f32_to_bf16_rne(m1 * inv_rms * (1.0f + bf16_to_f32(k_norm_w[d1])));

    const float rot0 = apply_qsa_k_group_rope64_wave64(
        bf16_to_f32(b0), cos_sin, positions, mrope_pos_3d, rope_delta_dev,
        token_to_req_slot, tok, req, p0, lane);

    uint16_t* dst = k_comp_paged + (int64_t(phys_blk) * kQsaGroupsPerKvBlock + g_in_blk) * 128;
    dst[d0] = f32_to_bf16_rne(rot0);
    dst[d1] = b1;
}

__global__ __launch_bounds__(64, 8)
void qsa_paged_update_ring_tail_kernel(
    const uint16_t* __restrict__ qk_idx_bf16,
    const int64_t*  __restrict__ positions,
    const int32_t*  __restrict__ token_to_req_slot,
    uint16_t*       __restrict__ k_raw_ring,
    int32_t                      num_tokens
) {
    const int tok  = blockIdx.x;
    const int lane = threadIdx.x;
    const int64_t pos = positions[tok];
    if (pos < 0) return;

    const int req = token_to_req_slot[tok];
    if (req < 0) return;

    if (tok + kQsaRawRingSlots < num_tokens && token_to_req_slot[tok + kQsaRawRingSlots] == req) {
        return;
    }

    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(qk_idx_bf16 + int64_t(tok) * 640 + 512);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(
        k_raw_ring + (int64_t(req) * kQsaRawRingSlots + (pos & (kQsaRawRingSlots - 1))) * 128
    );
    dst32[lane] = src32[lane];
}

// ============================================================================
// 3B. TURBO V2 104-CU MFMA + 10-Bit Radix Histogram QSA Select Decode!
// ============================================================================

struct QsaDecodeMeta {
    int32_t cut_bin;
    int32_t above_cnt;
    int32_t cut_needed;
    int32_t emit_above;
    int32_t cand_cnt;
    int32_t overflow;
    int32_t num_complete;
    int32_t use_scores;
};

struct QsaScratchLayout {
    int32_t*       g_hist;
    QsaDecodeMeta* g_meta;
    float*         g_above_val;
    int32_t*       g_above_idx;
    float*         g_cand_val;
    int32_t*       g_cand_idx;
    float*         g_scores;
    int32_t        max_cand;
    int32_t        max_scores;
};

__host__ __device__ __forceinline__ QsaScratchLayout make_qsa_scratch_layout(
    void* split_scratch, int32_t num_tokens
) {
    QsaScratchLayout L{};
    uint8_t* p = reinterpret_cast<uint8_t*>(split_scratch);
    const size_t T = static_cast<size_t>(num_tokens);
    L.g_hist = reinterpret_cast<int32_t*>(p);
    p += T * 1024 * sizeof(int32_t);
    L.g_meta = reinterpret_cast<QsaDecodeMeta*>(p);
    p += ((T * sizeof(QsaDecodeMeta) + 255) & ~size_t(255));
    L.g_above_val = reinterpret_cast<float*>(p);
    p += T * 512 * sizeof(float);
    L.g_above_idx = reinterpret_cast<int32_t*>(p);
    p += T * 512 * sizeof(int32_t);

    if (num_tokens <= 8) {
        // Only use 1-CTA L2 score compaction for nc <= 4096 (ctx <= 16K); >= 16K uses 104-CU parallel Pass 3!
        L.max_cand   = 6144;
        L.max_scores = 4096;
        L.g_cand_val = reinterpret_cast<float*>(p);
        p += T * size_t(L.max_cand) * sizeof(float);
        L.g_cand_idx = reinterpret_cast<int32_t*>(p);
        p += T * size_t(L.max_cand) * sizeof(int32_t);
        L.g_scores   = reinterpret_cast<float*>(p);
    } else {
        L.max_cand   = 6144;
        L.max_scores = 0;
        L.g_cand_val = reinterpret_cast<float*>(p);
        p += T * size_t(L.max_cand) * sizeof(float);
        L.g_cand_idx = reinterpret_cast<int32_t*>(p);
        L.g_scores   = nullptr;
    }
    return L;
}

__device__ __forceinline__ void qsa_prepare_q_bf16_lds(
    const uint16_t* __restrict__ qk_idx_bf16,
    const uint16_t* __restrict__ q_norm_w,
    const float*    __restrict__ cos_sin,
    const int64_t*  __restrict__ positions,
    const int64_t*  __restrict__ mrope_pos_3d,
    const int64_t*  __restrict__ rope_delta_dev,
    int tok, int wave, int lane,
    uint16_t* s_q_bf16
) {
    const int d0 = lane;
    const int d1 = lane + 64;
    const uint16_t* q_src = qk_idx_bf16 + int64_t(tok) * 640 + wave * 128;
    const float x0 = bf16_to_f32(q_src[d0]);
    const float x1 = bf16_to_f32(q_src[d1]);
    const float sq      = wave64_sum_dpp(x0 * x0 + x1 * x1);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + kRmsNormEps);
    const uint16_t b0   = f32_to_bf16_rne(x0 * inv_rms * (1.0f + bf16_to_f32(q_norm_w[d0])));
    const uint16_t b1   = f32_to_bf16_rne(x1 * inv_rms * (1.0f + bf16_to_f32(q_norm_w[d1])));
    const float rot0    = apply_qsa_q_rope64_wave64(
        bf16_to_f32(b0), cos_sin, positions, mrope_pos_3d, rope_delta_dev, tok, lane);
    s_q_bf16[wave * 128 + d0] = f32_to_bf16_rne(rot0);
    s_q_bf16[wave * 128 + d1] = b1;
}

__global__ __launch_bounds__(256, 4)
void qsa_idx_zero_hist_kernel(int32_t* __restrict__ g_hist, int32_t total_ints) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx < total_ints) g_hist[idx] = 0;
}

template <int NT_CAP, bool FILTER_PASS>
__global__ __launch_bounds__(256, 2)
void qsa_idx_mfma_scan_kernel(
    const uint16_t* __restrict__ qk_idx_bf16,
    const uint16_t* __restrict__ q_norm_w,
    const float*    __restrict__ cos_sin,
    const int64_t*  __restrict__ positions,
    const int64_t*  __restrict__ mrope_pos_3d,
    const int64_t*  __restrict__ rope_delta_dev,
    const int32_t*  __restrict__ token_to_req_slot,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const uint4*    __restrict__ k_comp_u4,
    void*                        split_scratch,
    int32_t                      num_tokens,
    int32_t                      ctas_per_group
) {
    constexpr int   P0_BINS     = 1024;
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    auto bin10 = [](uint32_t k) -> uint32_t { return bin10_fine(k); };

    const QsaScratchLayout L = make_qsa_scratch_layout(split_scratch, num_tokens);
    const int cta_id   = int(blockIdx.x);
    const int tok_base = int(blockIdx.y) * NT_CAP;
    const int grp_nt   = ((num_tokens - tok_base) < NT_CAP) ? (num_tokens - tok_base) : NT_CAP;
    if (grp_nt <= 0) return;

    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int n_col  = lane & 15;
    const int k_grp  = lane >> 4;

    int32_t reqs[NT_CAP];
    int64_t ncomp[NT_CAP];
    int64_t max_ncomp = 0;
    const int64_t max_grps_bt = int64_t(bt_stride) * kQsaGroupsPerKvBlock;
    bool all_same_req = true;
    [[maybe_unused]] bool any_needs_filter = false;

    #pragma unroll
    for (int t = 0; t < NT_CAP; ++t) {
        if (t < grp_nt) {
            const int tok_g = tok_base + t;
            reqs[t] = token_to_req_slot[tok_g];
            int64_t p  = positions[tok_g];
            int64_t nc = (p >= 0) ? ((p + 1) / 4) : 0;
            if (nc > max_grps_bt) nc = max_grps_bt;
            ncomp[t] = nc;
            if (nc > max_ncomp) max_ncomp = nc;
            if (reqs[t] != reqs[0] || reqs[t] < 0) all_same_req = false;
            if constexpr (FILTER_PASS) {
                const QsaDecodeMeta m = L.g_meta[tok_g];
                if (m.num_complete > 512 && m.use_scores == 0) any_needs_filter = true;
            }
        } else {
            reqs[t]  = -1;
            ncomp[t] = 0;
        }
    }

    if constexpr (FILTER_PASS) {
        if (all_same_req && !any_needs_filter) return;
    }

    union ScanLds {
        uint4    k_u4[4][16][16];        // 16,384 B (XOR-swizzled!)
        uint2    k_u2[4][16][32];        // 16,384 B
        uint16_t q[NT_CAP][4 * 128];     // <= 4,096 B
    };
    alignas(16) __shared__ ScanLds s_kq;
    __shared__ int32_t s_hist[NT_CAP][FILTER_PASS ? 1 : P0_BINS];

    const int ld_g0 = lane >> 4;
    const int ld_u4 = lane & 15;

    if (all_same_req && max_ncomp > 512) {
        #pragma unroll
        for (int t = 0; t < NT_CAP; ++t) {
            if (t < grp_nt) {
                qsa_prepare_q_bf16_lds(qk_idx_bf16, q_norm_w, cos_sin, positions,
                                       mrope_pos_3d, rope_delta_dev, tok_base + t, wave, lane, s_kq.q[t]);
            }
        }
        if constexpr (!FILTER_PASS) {
            for (int i = tid; i < grp_nt * P0_BINS; i += 256) (&s_hist[0][0])[i] = 0;
        }
        __syncthreads();

        Bf16x4 a_reg[8];
        const int m_tok  = n_col >> 2;
        const int m_head = n_col & 3;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            if (m_tok < grp_nt) {
                const uint2 qw = *reinterpret_cast<const uint2*>(&s_kq.q[m_tok][m_head * 128 + ks * 16 + k_grp * 4]);
                a_reg[ks] = __builtin_bit_cast(Bf16x4, qw);
            } else {
                const uint2 zu = make_uint2(0u, 0u);
                a_reg[ks] = __builtin_bit_cast(Bf16x4, zu);
            }
        }
        __syncthreads();

        const int my_tok_g      = tok_base + k_grp;
        const bool my_tok_valid = (k_grp < grp_nt) && (ncomp[k_grp] > 512);
        const int64_t my_nc     = (k_grp < grp_nt) ? ncomp[k_grp] : 0;
        const bool write_scores = (!FILTER_PASS) && my_tok_valid && (L.g_scores != nullptr) && (my_nc <= L.max_scores);
        float* my_scores_row    = write_scores ? (L.g_scores + int64_t(my_tok_g) * L.max_scores) : nullptr;

        uint32_t my_cut_bin = 0u;
        bool     my_do_filt = false;
        if constexpr (FILTER_PASS) {
            if (k_grp < grp_nt) {
                const QsaDecodeMeta m = L.g_meta[my_tok_g];
                my_cut_bin = uint32_t(m.cut_bin);
                my_do_filt = (m.num_complete > 512) && (m.use_scores == 0);
            }
        }

        const int32_t* bt_row  = block_table + int64_t(reqs[0]) * bt_stride;
        const int64_t num_blks = (max_ncomp + kQsaGroupsPerKvBlock - 1) / kQsaGroupsPerKvBlock;

        for (int64_t blk = int64_t(cta_id) * 4 + wave; blk < num_blks; blk += int64_t(ctas_per_group) * 4) {
            const int32_t phys_blk = bt_row[blk];
            const int64_t g0 = blk * kQsaGroupsPerKvBlock;
            if (phys_blk < 0) {
                if constexpr (!FILTER_PASS) {
                    if (write_scores && my_tok_valid && g0 + n_col < my_nc) {
                        my_scores_row[g0 + n_col] = -__builtin_inff();
                    }
                }
                continue;
            }

            const uint4* k_blk = k_comp_u4 + int64_t(phys_blk) * (kQsaGroupsPerKvBlock * 16);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int gi  = p * 4 + ld_g0;
                const U32x4 v = __builtin_nontemporal_load(
                    reinterpret_cast<const U32x4*>(k_blk + gi * 16 + ld_u4));
                *reinterpret_cast<U32x4*>(&s_kq.k_u4[wave][gi][ld_u4 ^ (gi & 15)]) = v;
            }
            asm volatile("" ::: "memory");

            Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < 8; ks += 2) {
                const uint2 kw0 = s_kq.k_u2[wave][n_col][((ks + 0) * 4 + k_grp) ^ ((n_col & 15) << 1)];
                const uint2 kw1 = s_kq.k_u2[wave][n_col][((ks + 1) * 4 + k_grp) ^ ((n_col & 15) << 1)];
                acc = mfma_bf16_k32_pair(
                    a_reg[ks], a_reg[ks + 1],
                    __builtin_bit_cast(Bf16x4, kw0), __builtin_bit_cast(Bf16x4, kw1), acc);
            }

            const int64_t g = g0 + n_col;
            if constexpr (!FILTER_PASS) {
                if (my_tok_valid && g < my_nc) {
                    const float sc = (fmaxf(0.0f, acc[0]) + fmaxf(0.0f, acc[1]) +
                                      fmaxf(0.0f, acc[2]) + fmaxf(0.0f, acc[3])) * kInvSqrt128;
                    if (write_scores) my_scores_row[g] = sc;
                    atomicAdd(&s_hist[k_grp][bin10(f32_to_desc_key(sc))], 1);
                }
            } else {
                float sc = 0.0f;
                bool is_above = false, is_cut = false;
                if (my_do_filt && g < my_nc) {
                    sc = (fmaxf(0.0f, acc[0]) + fmaxf(0.0f, acc[1]) +
                          fmaxf(0.0f, acc[2]) + fmaxf(0.0f, acc[3])) * kInvSqrt128;
                    const uint32_t bin = bin10(f32_to_desc_key(sc));
                    is_above = (bin < my_cut_bin);
                    is_cut   = (bin == my_cut_bin);
                }
                const uint64_t amask_all = __ballot(is_above);
                const uint64_t cmask_all = __ballot(is_cut);
                const uint32_t grp_shift = uint32_t(k_grp * 16);
                const uint32_t amask16   = uint32_t((amask_all >> grp_shift) & 0xFFFFu);
                if (amask16) {
                    int base = 0;
                    if (n_col == 0) base = atomicAdd(&L.g_meta[my_tok_g].emit_above, __popc(amask16));
                    base = __shfl(base, k_grp * 16, 64);
                    if (is_above) {
                        const int slot = base + __popc(amask16 & ((1u << n_col) - 1u));
                        if (slot < 512) {
                            L.g_above_val[int64_t(my_tok_g) * 512 + slot] = sc;
                            L.g_above_idx[int64_t(my_tok_g) * 512 + slot] = int32_t(g);
                        }
                    }
                }
                const uint32_t cmask16 = uint32_t((cmask_all >> grp_shift) & 0xFFFFu);
                if (cmask16) {
                    const int ccnt = __popc(cmask16);
                    int base = 0;
                    if (n_col == 0) base = atomicAdd(&L.g_meta[my_tok_g].cand_cnt, ccnt);
                    base = __shfl(base, k_grp * 16, 64);
                    if (base + ccnt <= L.max_cand) {
                        if (is_cut) {
                            const int slot = base + __popc(cmask16 & ((1u << n_col) - 1u));
                            L.g_cand_val[int64_t(my_tok_g) * L.max_cand + slot] = sc;
                            L.g_cand_idx[int64_t(my_tok_g) * L.max_cand + slot] = int32_t(g);
                        }
                    } else if (n_col == 0) {
                        L.g_meta[my_tok_g].overflow = 1;
                    }
                }
            }
        }

        if constexpr (!FILTER_PASS) {
            __syncthreads();
            for (int t = 0; t < grp_nt; ++t) {
                if (ncomp[t] <= 512) continue;
                int32_t* gh = L.g_hist + int64_t(tok_base + t) * P0_BINS;
                #pragma unroll
                for (int i = tid; i < P0_BINS; i += 256) {
                    const int32_t c = s_hist[t][i];
                    if (c > 0) atomicAdd(&gh[i], c);
                }
            }
        }
        return;
    }

    const int local_t  = cta_id % grp_nt;
    const int tok      = tok_base + local_t;
    const int sub_cta  = cta_id / grp_nt;
    const int sub_ctas = (ctas_per_group - local_t + grp_nt - 1) / grp_nt;
    const int req      = token_to_req_slot[tok];
    int64_t nc         = (positions[tok] >= 0) ? ((positions[tok] + 1) / 4) : 0;
    if (nc > max_grps_bt) nc = max_grps_bt;
    if (req < 0 || nc <= 512) return;

    uint32_t my_cut_bin = 0u;
    if constexpr (FILTER_PASS) {
        const QsaDecodeMeta m = L.g_meta[tok];
        if (m.num_complete <= 512 || m.use_scores != 0) return;
        my_cut_bin = uint32_t(m.cut_bin);
    }

    qsa_prepare_q_bf16_lds(qk_idx_bf16, q_norm_w, cos_sin, positions,
                           mrope_pos_3d, rope_delta_dev, tok, wave, lane, s_kq.q[0]);
    if constexpr (!FILTER_PASS) {
        #pragma unroll
        for (int i = tid; i < P0_BINS; i += 256) s_hist[0][i] = 0;
    }
    __syncthreads();

    Bf16x4 a_reg[8];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        if (n_col < 4) {
            const uint2 qw = *reinterpret_cast<const uint2*>(&s_kq.q[0][n_col * 128 + ks * 16 + k_grp * 4]);
            a_reg[ks] = __builtin_bit_cast(Bf16x4, qw);
        } else {
            const uint2 zu = make_uint2(0u, 0u);
            a_reg[ks] = __builtin_bit_cast(Bf16x4, zu);
        }
    }
    __syncthreads();

    const bool write_scores = (!FILTER_PASS) && (L.g_scores != nullptr) && (nc <= L.max_scores);
    float* my_scores_row    = write_scores ? (L.g_scores + int64_t(tok) * L.max_scores) : nullptr;
    const int32_t* bt_row   = block_table + int64_t(req) * bt_stride;
    const int64_t num_blks  = (nc + kQsaGroupsPerKvBlock - 1) / kQsaGroupsPerKvBlock;

    for (int64_t blk = int64_t(sub_cta) * 4 + wave; blk < num_blks; blk += int64_t(sub_ctas) * 4) {
        const int32_t phys_blk = bt_row[blk];
        const int64_t g0 = blk * kQsaGroupsPerKvBlock;
        if (phys_blk < 0) {
            if constexpr (!FILTER_PASS) {
                if (write_scores && k_grp == 0 && g0 + n_col < nc) {
                    my_scores_row[g0 + n_col] = -__builtin_inff();
                }
            }
            continue;
        }

        const uint4* k_blk = k_comp_u4 + int64_t(phys_blk) * (kQsaGroupsPerKvBlock * 16);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int gi  = p * 4 + ld_g0;
            const U32x4 v = __builtin_nontemporal_load(
                reinterpret_cast<const U32x4*>(k_blk + gi * 16 + ld_u4));
            *reinterpret_cast<U32x4*>(&s_kq.k_u4[wave][gi][ld_u4 ^ (gi & 15)]) = v;
        }
        asm volatile("" ::: "memory");

        Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int ks = 0; ks < 8; ks += 2) {
            const uint2 kw0 = s_kq.k_u2[wave][n_col][((ks + 0) * 4 + k_grp) ^ ((n_col & 15) << 1)];
            const uint2 kw1 = s_kq.k_u2[wave][n_col][((ks + 1) * 4 + k_grp) ^ ((n_col & 15) << 1)];
            acc = mfma_bf16_k32_pair(
                a_reg[ks], a_reg[ks + 1],
                __builtin_bit_cast(Bf16x4, kw0), __builtin_bit_cast(Bf16x4, kw1), acc);
        }

        const int64_t g = g0 + n_col;
        if constexpr (!FILTER_PASS) {
            if (k_grp == 0 && g < nc) {
                const float sc = (fmaxf(0.0f, acc[0]) + fmaxf(0.0f, acc[1]) +
                                  fmaxf(0.0f, acc[2]) + fmaxf(0.0f, acc[3])) * kInvSqrt128;
                if (write_scores) my_scores_row[g] = sc;
                atomicAdd(&s_hist[0][bin10(f32_to_desc_key(sc))], 1);
            }
        } else {
            float sc = 0.0f;
            bool is_above = false, is_cut = false;
            if (k_grp == 0 && g < nc) {
                sc = (fmaxf(0.0f, acc[0]) + fmaxf(0.0f, acc[1]) +
                      fmaxf(0.0f, acc[2]) + fmaxf(0.0f, acc[3])) * kInvSqrt128;
                const uint32_t bin = bin10(f32_to_desc_key(sc));
                is_above = (bin < my_cut_bin);
                is_cut   = (bin == my_cut_bin);
            }
            const uint32_t amask16 = uint32_t(__ballot(is_above) & 0xFFFFULL);
            if (amask16) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&L.g_meta[tok].emit_above, __popc(amask16));
                base = __shfl(base, 0, 64);
                if (is_above) {
                    const int slot = base + __popc(amask16 & ((1u << n_col) - 1u));
                    if (slot < 512) {
                        L.g_above_val[int64_t(tok) * 512 + slot] = sc;
                        L.g_above_idx[int64_t(tok) * 512 + slot] = int32_t(g);
                    }
                }
            }
            const uint32_t cmask16 = uint32_t(__ballot(is_cut) & 0xFFFFULL);
            if (cmask16) {
                const int ccnt = __popc(cmask16);
                int base = 0;
                if (lane == 0) base = atomicAdd(&L.g_meta[tok].cand_cnt, ccnt);
                base = __shfl(base, 0, 64);
                if (base + ccnt <= L.max_cand) {
                    if (is_cut) {
                        const int slot = base + __popc(cmask16 & ((1u << n_col) - 1u));
                        L.g_cand_val[int64_t(tok) * L.max_cand + slot] = sc;
                        L.g_cand_idx[int64_t(tok) * L.max_cand + slot] = int32_t(g);
                    }
                } else if (lane == 0) {
                    L.g_meta[tok].overflow = 1;
                }
            }
        }
    }

    if constexpr (!FILTER_PASS) {
        __syncthreads();
        int32_t* gh = L.g_hist + int64_t(tok) * P0_BINS;
        #pragma unroll
        for (int i = tid; i < P0_BINS; i += 256) {
            const int32_t c = s_hist[0][i];
            if (c > 0) atomicAdd(&gh[i], c);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void qsa_idx_cut_and_fastcompact_kernel(
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ token_to_req_slot,
    int32_t                     bt_stride,
    void*                       split_scratch,
    int32_t*       __restrict__ out_topk_indices,
    int32_t                     num_tokens
) {
    constexpr int P0_BINS = 1024;
    auto bin10 = [](uint32_t k) -> uint32_t { return bin10_fine(k); };
    const QsaScratchLayout L = make_qsa_scratch_layout(split_scratch, num_tokens);

    const int tok  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const int64_t pos = positions[tok];
    int64_t nc = (pos >= 0) ? ((pos + 1) / 4) : 0;
    const int64_t max_grps_bt = int64_t(bt_stride) * kQsaGroupsPerKvBlock;
    if (nc > max_grps_bt) nc = max_grps_bt;

    int32_t* out_row = out_topk_indices + int64_t(tok) * 2051;
    if (nc <= 512) {
        const int valid_toks = int(nc * 4);
        for (int i = tid; i < 2048; i += 256) out_row[i] = (i < valid_toks) ? i : -1;
        if (tid < 3) {
            const int64_t tail_pos = nc * 4 + tid;
            out_row[2048 + tid] = (tail_pos <= pos) ? int32_t(tail_pos) : -1;
        }
        if (tid == 0) L.g_meta[tok] = {0, 0, 0, 0, 0, 0, int32_t(nc), 1};
        return;
    }
    if (token_to_req_slot[tok] < 0) {
        if (tid == 0) L.g_meta[tok] = {0, 0, 0, 0, 0, 0, 0, 1};
        return;
    }

    const int32_t* gh = L.g_hist + int64_t(tok) * P0_BINS;
    const int32_t b0 = gh[4 * tid + 0];
    const int32_t b1 = gh[4 * tid + 1];
    const int32_t b2 = gh[4 * tid + 2];
    const int32_t b3 = gh[4 * tid + 3];
    const int32_t s4 = b0 + b1 + b2 + b3;

    int32_t inc = s4;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        int32_t x = __shfl_up(inc, d, 64);
        if (lane >= d) inc += x;
    }
    __shared__ int32_t s_wsum[4];
    __shared__ int32_t s_cut[2];
    if (lane == 63) s_wsum[wave] = inc;
    if (tid == 0) { s_cut[0] = 1024; s_cut[1] = 0; }
    __syncthreads();

    int32_t bw = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) if (w < wave) bw += s_wsum[w];
    const int32_t excl = bw + inc - s4;
    const int32_t incl = bw + inc;

    if (excl < 512 && incl >= 512) {
        if      (excl + b0 >= 512)           { s_cut[0] = 4 * tid + 0; s_cut[1] = excl; }
        else if (excl + b0 + b1 >= 512)      { s_cut[0] = 4 * tid + 1; s_cut[1] = excl + b0; }
        else if (excl + b0 + b1 + b2 >= 512) { s_cut[0] = 4 * tid + 2; s_cut[1] = excl + b0 + b1; }
        else                                 { s_cut[0] = 4 * tid + 3; s_cut[1] = excl + b0 + b1 + b2; }
    }
    __syncthreads();

    const int32_t cut_bin    = s_cut[0];
    const int32_t above_cnt  = s_cut[1];
    const int32_t use_scores = (L.g_scores != nullptr && nc <= L.max_scores) ? 1 : 0;

    if (tid == 0) {
        L.g_meta[tok] = {cut_bin, above_cnt, 512 - above_cnt, 0, 0, 0, int32_t(nc), use_scores};
    }

    if (use_scores) {
        __shared__ int32_t s_ea, s_cc, s_ovf;
        if (tid == 0) { s_ea = 0; s_cc = 0; s_ovf = 0; }
        __syncthreads();

        const float* sr = L.g_scores + int64_t(tok) * L.max_scores;
        float*   av = L.g_above_val + int64_t(tok) * 512;
        int32_t* ai = L.g_above_idx + int64_t(tok) * 512;
        float*   cv = L.g_cand_val  + int64_t(tok) * L.max_cand;
        int32_t* ci = L.g_cand_idx  + int64_t(tok) * L.max_cand;
        const uint32_t cbin = uint32_t(cut_bin);
        const int32_t  nc32 = int32_t(nc);

        auto proc = [&](bool ok, float sc, int32_t g) {
            bool is_ab = false, is_cu = false;
            if (ok && sc >= 0.0f) {
                const uint32_t bin = bin10(f32_to_desc_key(sc));
                is_ab = (bin < cbin);
                is_cu = (bin == cbin);
            }
            const uint64_t am = __ballot(is_ab);
            if (am) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&s_ea, __popcll(am));
                base = __shfl(base, 0, 64);
                if (is_ab) {
                    const int slot = base + __popcll(am & ((1ULL << lane) - 1ULL));
                    if (slot < 512) { av[slot] = sc; ai[slot] = g; }
                }
            }
            const uint64_t cm = __ballot(is_cu);
            if (cm) {
                const int ccnt = __popcll(cm);
                int base = 0;
                if (lane == 0) base = atomicAdd(&s_cc, ccnt);
                base = __shfl(base, 0, 64);
                if (base + ccnt <= L.max_cand) {
                    if (is_cu) {
                        const int slot = base + __popcll(cm & ((1ULL << lane) - 1ULL));
                        cv[slot] = sc; ci[slot] = g;
                    }
                } else if (lane == 0) {
                    s_ovf = 1;
                }
            }
        };

        const int32_t v4 = nc32 >> 2;
        const float4* sr4 = reinterpret_cast<const float4*>(sr);
        for (int32_t vb = 0; vb < v4; vb += 256) {
            const int32_t vi = vb + tid;
            const bool    ok = (vi < v4);
            const float4  v  = ok ? sr4[vi] : make_float4(0.f, 0.f, 0.f, 0.f);
            const int32_t g0 = vi << 2;
            proc(ok, v.x, g0 + 0); proc(ok, v.y, g0 + 1);
            proc(ok, v.z, g0 + 2); proc(ok, v.w, g0 + 3);
        }
        {
            const int32_t g  = (v4 << 2) + tid;
            const bool    ok = (g < nc32);
            proc(ok, ok ? sr[g] : 0.0f, g);
        }

        __syncthreads();
        if (tid == 0) {
            L.g_meta[tok].emit_above = s_ea;
            L.g_meta[tok].cand_cnt   = s_cc;
            L.g_meta[tok].overflow   = s_ovf;
        }
    }
}

__global__ __launch_bounds__(256, 2)
void qsa_idx_finalize_top512_kernel(
    const uint16_t* __restrict__ qk_idx_bf16,
    const uint16_t* __restrict__ q_norm_w,
    const float*    __restrict__ cos_sin,
    const int64_t*  __restrict__ positions,
    const int64_t*  __restrict__ mrope_pos_3d,
    const int64_t*  __restrict__ rope_delta_dev,
    const int32_t*  __restrict__ token_to_req_slot,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const uint4*    __restrict__ k_comp_u4,
    void*                        split_scratch,
    int32_t*        __restrict__ out_topk_indices,
    int32_t                      num_tokens
) {
    constexpr float kNegInf     = -__builtin_inff();
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const QsaScratchLayout L    = make_qsa_scratch_layout(split_scratch, num_tokens);

    const int tok  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const QsaDecodeMeta meta = L.g_meta[tok];
    if (meta.num_complete <= 512) return;

    const int64_t pos = positions[tok];
    const int64_t nc  = meta.num_complete;

    __shared__ float    s_val[512];
    __shared__ int32_t  s_idx[512];
    __shared__ float    s_cut_v[512];
    __shared__ int32_t  s_cut_i[512];
    __shared__ int32_t  s_hist[1024];
    __shared__ int32_t  s_wsum[4];
    __shared__ int32_t  s_m[8];

    if (meta.overflow == 0) {
        const float*   av = L.g_above_val + int64_t(tok) * 512;
        const int32_t* ai = L.g_above_idx + int64_t(tok) * 512;
        const float*   cv = L.g_cand_val  + int64_t(tok) * L.max_cand;
        const int32_t* ci = L.g_cand_idx  + int64_t(tok) * L.max_cand;

        const int32_t ab = (meta.emit_above < 512) ? meta.emit_above : 512;
        for (int i = tid; i < 512; i += 256) {
            s_val[i] = (i < ab) ? av[i] : kNegInf;
            s_idx[i] = (i < ab) ? ai[i] : -1;
        }
        if (tid == 0) s_m[0] = ab;
        __syncthreads();

        const int32_t cc = meta.cand_cnt;
        int32_t needed   = 512 - ab;
        if (needed > 0 && cc > 0) {
            if (cc <= needed) {
                for (int i = tid; i < cc; i += 256) {
                    s_val[ab + i] = cv[i];
                    s_idx[ab + i] = ci[i];
                }
                __syncthreads();
            } else if (cc <= 512) {
                // Ultra-fast common path (cc <= 512!): load into s_cut and sort in 0-6 barriers!
                for (int i = tid; i < 512; i += 256) {
                    s_cut_v[i] = (i < cc) ? cv[i] : kNegInf;
                    s_cut_i[i] = (i < cc) ? ci[i] : -1;
                }
                __syncthreads();
                if (cc <= 128) {
                    if (tid < 64) {
                        #pragma unroll
                        for (int k = 2; k <= 128; k <<= 1) {
                            for (int j = k >> 1; j > 0; j >>= 1) {
                                const int lm = j - 1, i = ((tid & ~lm) << 1) | (tid & lm), ixj = i | j;
                                const bool dsc = ((i & k) == 0);
                                const float va = s_cut_v[i], vb = s_cut_v[ixj];
                                const int32_t ia = s_cut_i[i], ib = s_cut_i[ixj];
                                const bool agb = score_gt(va, ia, vb, ib);
                                if (dsc ? (!agb && !(va == vb && ia == ib)) : agb) {
                                    s_cut_v[i] = vb; s_cut_v[ixj] = va;
                                    s_cut_i[i] = ib; s_cut_i[ixj] = ia;
                                }
                                asm volatile("" ::: "memory");
                            }
                        }
                    }
                    __syncthreads();
                } else {
                    bitonic_sort_512_desc_fast(s_cut_v, s_cut_i, tid);
                }
                for (int i = tid; i < needed; i += 256) {
                    s_val[ab + i] = s_cut_v[i];
                    s_idx[ab + i] = s_cut_i[i];
                }
                __syncthreads();
            } else {
                // General >512 candidates in cut_bin: 4-pass 8-bit radix select over cv/ci
                uint32_t prefix = 0u;
                uint32_t pmask  = 0u;
                const int shifts[4]  = {24, 16, 8, 0};
                const int start_pass = 0;

                for (int pass = start_pass; pass < 4; ++pass) {
                    const int sh = shifts[pass];
                    s_hist[tid] = 0;
                    __syncthreads();
                    for (int i = tid; i < cc; i += 256) {
                        const uint32_t k = f32_to_desc_key(cv[i]);
                        if ((k & pmask) == prefix) atomicAdd(&s_hist[(k >> sh) & 0xFFu], 1);
                    }
                    __syncthreads();
                    const int32_t cnt = s_hist[tid];
                    int32_t inc = cnt;
                    #pragma unroll
                    for (int d = 1; d < 64; d <<= 1) {
                        int32_t x = __shfl_up(inc, d, 64);
                        if (lane >= d) inc += x;
                    }
                    if (lane == 63) s_wsum[wave] = inc;
                    __syncthreads();
                    int32_t bw = 0;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) if (w < wave) bw += s_wsum[w];
                    const int32_t excl = bw + inc - cnt;
                    const int32_t incl = bw + inc;
                    if (excl < needed && incl >= needed) { s_m[1] = tid; s_m[2] = excl; }
                    __syncthreads();
                    const uint32_t cbin  = uint32_t(s_m[1]);
                    const int32_t  above = s_m[2];
                    if (above > 0) {
                        for (int i = tid; i < cc; i += 256) {
                            const uint32_t k = f32_to_desc_key(cv[i]);
                            const bool hit = ((k & pmask) == prefix) && (((k >> sh) & 0xFFu) < cbin);
                            const uint64_t mask = __ballot(hit);
                            if (mask) {
                                int base = 0;
                                if (lane == 0) base = atomicAdd(&s_m[0], __popcll(mask));
                                base = __shfl(base, 0, 64);
                                if (hit) {
                                    const int slot = base + __popcll(mask & ((1ULL << lane) - 1ULL));
                                    if (slot < 512) { s_val[slot] = cv[i]; s_idx[slot] = ci[i]; }
                                }
                            }
                        }
                    }
                    __syncthreads();
                    prefix |= (cbin << sh);
                    pmask  |= (0xFFu << sh);
                    needed -= above;
                    if (needed <= 0) break;
                }
                if (needed > 0) {
                    uint32_t iprefix = 0u, ipmask = 0u;
                    int32_t  ineed   = needed;
                    for (int ipass = 0; ipass < 4; ++ipass) {
                        const int ishift = 24 - ipass * 8;
                        s_hist[tid] = 0;
                        __syncthreads();
                        for (int i = tid; i < cc; i += 256) {
                            if (f32_to_desc_key(cv[i]) == prefix) {
                                const uint32_t gi = uint32_t(ci[i]);
                                if ((gi & ipmask) == iprefix) atomicAdd(&s_hist[(gi >> ishift) & 0xFFu], 1);
                            }
                        }
                        __syncthreads();
                        const int32_t cnt = s_hist[tid];
                        int32_t inc = cnt;
                        #pragma unroll
                        for (int d = 1; d < 64; d <<= 1) {
                            int32_t x = __shfl_up(inc, d, 64);
                            if (lane >= d) inc += x;
                        }
                        if (lane == 63) s_wsum[wave] = inc;
                        __syncthreads();
                        int32_t bw = 0;
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) if (w < wave) bw += s_wsum[w];
                        const int32_t excl = bw + inc - cnt;
                        const int32_t incl = bw + inc;
                        if (excl < ineed && incl >= ineed) { s_m[1] = tid; s_m[2] = excl; }
                        __syncthreads();
                        const uint32_t cbin  = uint32_t(s_m[1]);
                        const int32_t  above = s_m[2];
                        if (above > 0) {
                            for (int i = tid; i < cc; i += 256) {
                                bool hit = false;
                                if (f32_to_desc_key(cv[i]) == prefix) {
                                    const uint32_t gi = uint32_t(ci[i]);
                                    hit = ((gi & ipmask) == iprefix) && (((gi >> ishift) & 0xFFu) < cbin);
                                }
                                const uint64_t mask = __ballot(hit);
                                if (mask) {
                                    int base = 0;
                                    if (lane == 0) base = atomicAdd(&s_m[0], __popcll(mask));
                                    base = __shfl(base, 0, 64);
                                    if (hit) {
                                        const int slot = base + __popcll(mask & ((1ULL << lane) - 1ULL));
                                        if (slot < 512) { s_val[slot] = cv[i]; s_idx[slot] = ci[i]; }
                                    }
                                }
                            }
                        }
                        __syncthreads();
                        iprefix |= (cbin << ishift);
                        ipmask  |= (0xFFu << ishift);
                        ineed   -= above;
                        if (ineed <= 0) break;
                    }
                    if (ineed > 0) {
                        for (int i = tid; i < cc; i += 256) {
                            const bool hit = (f32_to_desc_key(cv[i]) == prefix) && (uint32_t(ci[i]) == iprefix);
                            const uint64_t mask = __ballot(hit);
                            if (mask) {
                                int base = 0;
                                if (lane == 0) base = atomicAdd(&s_m[0], __popcll(mask));
                                base = __shfl(base, 0, 64);
                                if (hit) {
                                    const int slot = base + __popcll(mask & ((1ULL << lane) - 1ULL));
                                    if (slot < 512) { s_val[slot] = cv[i]; s_idx[slot] = ci[i]; }
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }
        }
    } else {
        // Adversarial overflow fallback
        __shared__ uint16_t s_q[4 * 128];
        __shared__ float    s_bv[1024];
        __shared__ int32_t  s_bi[1024];
        qsa_prepare_q_bf16_lds(qk_idx_bf16, q_norm_w, cos_sin, positions,
                               mrope_pos_3d, rope_delta_dev, tok, wave, lane, s_q);
        for (int i = tid; i < 512; i += 256) { s_val[i] = kNegInf; s_idx[i] = -1; }
        if (tid == 0) s_m[0] = 0;
        __syncthreads();

        const int half  = lane >> 5;
        const int hlane = lane & 31;
        const int qd    = hlane * 4;
        const float q0_0 = bf16_to_f32(s_q[0*128+qd+0]), q0_1 = bf16_to_f32(s_q[0*128+qd+1]),
                    q0_2 = bf16_to_f32(s_q[0*128+qd+2]), q0_3 = bf16_to_f32(s_q[0*128+qd+3]);
        const float q1_0 = bf16_to_f32(s_q[1*128+qd+0]), q1_1 = bf16_to_f32(s_q[1*128+qd+1]),
                    q1_2 = bf16_to_f32(s_q[1*128+qd+2]), q1_3 = bf16_to_f32(s_q[1*128+qd+3]);
        const float q2_0 = bf16_to_f32(s_q[2*128+qd+0]), q2_1 = bf16_to_f32(s_q[2*128+qd+1]),
                    q2_2 = bf16_to_f32(s_q[2*128+qd+2]), q2_3 = bf16_to_f32(s_q[2*128+qd+3]);
        const float q3_0 = bf16_to_f32(s_q[3*128+qd+0]), q3_1 = bf16_to_f32(s_q[3*128+qd+1]),
                    q3_2 = bf16_to_f32(s_q[3*128+qd+2]), q3_3 = bf16_to_f32(s_q[3*128+qd+3]);

        const int req = token_to_req_slot[tok];
        const int32_t* bt_row = block_table + int64_t(req) * bt_stride;
        const uint2* kc_u2    = reinterpret_cast<const uint2*>(k_comp_u4);
        const int64_t nblks   = (nc + kQsaGroupsPerKvBlock - 1) / kQsaGroupsPerKvBlock;

        float   min_val = kNegInf;
        int32_t min_idx = -1;

        for (int64_t blk = 0; blk < nblks; ++blk) {
            const int32_t phys_blk = bt_row[blk];
            if (phys_blk >= 0) {
                const uint2* kb = kc_u2 + int64_t(phys_blk) * (kQsaGroupsPerKvBlock * 32);
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int gi    = wave * 4 + p * 2 + half;
                    const int64_t g = blk * kQsaGroupsPerKvBlock + gi;
                    const bool ok   = (g < nc);
                    const uint2 kv  = ok ? kb[gi * 32 + hlane] : make_uint2(0u, 0u);
                    const float k0 = bf16_lo_to_f32(kv.x), k1 = bf16_hi_to_f32(kv.x);
                    const float k2 = bf16_lo_to_f32(kv.y), k3 = bf16_hi_to_f32(kv.y);
                    float s0 = fmaf(q0_3, k3, fmaf(q0_2, k2, fmaf(q0_1, k1, q0_0 * k0)));
                    float s1 = fmaf(q1_3, k3, fmaf(q1_2, k2, fmaf(q1_1, k1, q1_0 * k0)));
                    float s2 = fmaf(q2_3, k3, fmaf(q2_2, k2, fmaf(q2_1, k1, q2_0 * k0)));
                    float s3 = fmaf(q3_3, k3, fmaf(q3_2, k2, fmaf(q3_1, k1, q3_0 * k0)));
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) {
                        s0 += __shfl_xor(s0, off, 64); s1 += __shfl_xor(s1, off, 64);
                        s2 += __shfl_xor(s2, off, 64); s3 += __shfl_xor(s3, off, 64);
                    }
                    float sc = kNegInf; int32_t g32 = -1; bool beat = false;
                    if (hlane == 0 && ok) {
                        sc   = (fmaxf(0.f, s0) + fmaxf(0.f, s1) + fmaxf(0.f, s2) + fmaxf(0.f, s3)) * kInvSqrt128;
                        g32  = int32_t(g);
                        beat = score_gt(sc, g32, min_val, min_idx);
                    }
                    const uint64_t bm = __ballot(beat);
                    if (bm) {
                        int base = 0;
                        if (lane == 0) base = atomicAdd(&s_m[0], __popcll(bm));
                        base = __shfl(base, 0, 64);
                        if (beat) {
                            const int slot = base + __popcll(bm & ((1ULL << lane) - 1ULL));
                            s_bv[512 + slot] = sc; s_bi[512 + slot] = g32;
                        }
                    }
                }
            }
            if ((blk & 15) == 15 || blk + 1 == nblks) {
                __syncthreads();
                const int32_t cur_cnt = s_m[0];
                __syncthreads();
                if (cur_cnt >= 256 || (blk + 1 == nblks && cur_cnt > 0)) {
                    for (int i = tid; i < 512; i += 256) { s_bv[i] = s_val[i]; s_bi[i] = s_idx[i]; }
                    __syncthreads();
                    lds_radix_select_top512_fast(s_bv, s_bi, 512 + cur_cnt, s_val, s_idx,
                                                 s_hist, s_cut_v, s_cut_i, s_m, s_wsum, tid);
                    min_val = s_val[511]; min_idx = s_idx[511];
                    if (tid == 0) s_m[0] = 0;
                    __syncthreads();
                }
            }
        }
    }

    // 6-barrier wave-local sort -> bit-exact descending order!
    bitonic_sort_512_desc_fast(s_val, s_idx, tid);

    int32_t* out_row = out_topk_indices + int64_t(tok) * 2051;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int c    = tid + pass * 256;
        const int g    = s_idx[c];
        const int base = (g >= 0) ? (g * 4) : -1;
        out_row[c * 4 + 0] = (g >= 0) ? (base + 0) : -1;
        out_row[c * 4 + 1] = (g >= 0) ? (base + 1) : -1;
        out_row[c * 4 + 2] = (g >= 0) ? (base + 2) : -1;
        out_row[c * 4 + 3] = (g >= 0) ? (base + 3) : -1;
    }
    if (tid < 3) {
        const int64_t tail_pos = nc * 4 + tid;
        out_row[2048 + tid] = (tail_pos <= pos) ? int32_t(tail_pos) : -1;
    }
}

struct QsaPrefillLayout {
    QsaDecodeMeta* g_meta;     // [chunk_tokens]
    int32_t*       g_hist;     // [chunk_tokens, 256] (overlaps g_cand; live only in Pass 1 & Pass 2!)
    float*         g_cand_val; // [chunk_tokens, max_cand] (live only in Pass 3 & Pass 4!)
    int32_t*       g_cand_idx; // [chunk_tokens, max_cand]
    int32_t        max_cand;
};

__host__ __device__ __forceinline__ QsaPrefillLayout make_qsa_prefill_layout(
    void* split_scratch, int32_t chunk_tokens
) {
    QsaPrefillLayout L{};
    uint8_t* p = reinterpret_cast<uint8_t*>(split_scratch);
    const size_t C = static_cast<size_t>(chunk_tokens);
    L.g_meta = reinterpret_cast<QsaDecodeMeta*>(p);
    const size_t off_union = (C * sizeof(QsaDecodeMeta) + 255ULL) & ~size_t(255);
    const size_t rem_bytes = (sybila::kIndexerScratchBytes > off_union)
        ? (sybila::kIndexerScratchBytes - off_union) : 0ULL;
    L.g_hist = reinterpret_cast<int32_t*>(p + off_union);
    int32_t mc = static_cast<int32_t>(rem_bytes / (C * 8ULL));
    if (mc > 4096) mc = 4096;
    if (mc < 64)   mc = 64;
    L.max_cand   = mc;
    L.g_cand_val = reinterpret_cast<float*>(p + off_union);
    L.g_cand_idx = reinterpret_cast<int32_t*>(L.g_cand_val + C * static_cast<size_t>(mc));
    return L;
}

union QsaFinStageLds {
    uint4    k_u4[4][16][16]; // 16,384 B (XOR-swizzled)
    uint2    k_u2[4][16][32]; // 16,384 B
    uint16_t q[4][4 * 128];   //  4,096 B
    struct {
        int32_t hist[1024];   //  4,096 B
        float   cut_v[512];   //  2,048 B
        int32_t cut_i[512];   //  2,048 B
    } rad;
};

// 256-thread Top-512 finalize device helper for QSA Prefill Pass 4.
// Reads `above` staged in out_row[0..511] (val) / out_row[512..1023] (idx) + `g_cand` -> sorts -> writes 2051 indices.
__device__ __forceinline__ void qsa_finalize_1tok_device(
    const uint16_t* __restrict__ qk_idx_bf16,
    const uint16_t* __restrict__ q_norm_w,
    const float*    __restrict__ cos_sin,
    const int64_t*  __restrict__ positions,
    const int64_t*  __restrict__ mrope_pos_3d,
    const int64_t*  __restrict__ rope_delta_dev,
    const int32_t*  __restrict__ token_to_req_slot,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const uint4*    __restrict__ k_comp_u4,
    const QsaDecodeMeta*         meta_ptr,
    const float*                 cv,
    const int32_t*               ci,
    int32_t*        __restrict__ out_row,
    int32_t                      gtok,
    QsaFinStageLds&              stg,
    float                        s_val[512],
    int32_t                      s_idx[512],
    float                        s_bv[1024],
    int32_t                      s_bi[1024],
    int32_t                      s_m[8],
    int32_t                      s_wsum[4],
    int                          tid
) {
    constexpr float kNegInf     = -__builtin_inff();
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int n_col = lane & 15;
    const int k_grp = lane >> 4;

    const int32_t nc         = meta_ptr->num_complete;
    if (nc <= 512) return;
    const int32_t emit_above = meta_ptr->emit_above;
    const int32_t cand_cnt   = meta_ptr->cand_cnt;
    const int32_t overflow   = meta_ptr->overflow;
    const int64_t pos        = positions[gtok];

    if (overflow == 0) {
        const float*   av = reinterpret_cast<const float*>(out_row);
        const int32_t* ai = out_row + 512;
        const int32_t  ab = (emit_above < 512) ? emit_above : 512;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int i = tid + p * 256;
            s_val[i] = (i < ab) ? av[i] : kNegInf;
            s_idx[i] = (i < ab) ? ai[i] : -1;
        }
        if (tid == 0) s_m[0] = ab;
        __syncthreads();

        const int32_t cc = cand_cnt;
        int32_t needed   = 512 - ab;
        if (needed > 0 && cc > 0) {
            if (cc <= needed) {
                for (int i = tid; i < cc; i += 256) {
                    s_val[ab + i] = cv[i];
                    s_idx[ab + i] = ci[i];
                }
                __syncthreads();
            } else if (cc <= 512) {
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int i = tid + p * 256;
                    stg.rad.cut_v[i] = (i < cc) ? cv[i] : kNegInf;
                    stg.rad.cut_i[i] = (i < cc) ? ci[i] : -1;
                }
                __syncthreads();
                if (cc <= 128) bitonic_sort_128_wave0<true>(stg.rad.cut_v, stg.rad.cut_i, tid);
                else           bitonic_sort_512_desc_fast(stg.rad.cut_v, stg.rad.cut_i, tid);
                for (int i = tid; i < needed; i += 256) {
                    s_val[ab + i] = stg.rad.cut_v[i];
                    s_idx[ab + i] = stg.rad.cut_i[i];
                }
                __syncthreads();
            } else {
                // Exact 4-pass value radix + 4-pass index tie-break over cv/ci
                uint32_t prefix = 0u, pmask = 0u;
                for (int pass = 0; pass < 4; ++pass) {
                    const int sh = 24 - pass * 8;
                    stg.rad.hist[tid] = 0;
                    __syncthreads();
                    for (int i = tid; i < cc; i += 256) {
                        const uint32_t k = f32_to_desc_key(cv[i]);
                        if ((k & pmask) == prefix) atomicAdd(&stg.rad.hist[(k >> sh) & 0xFFu], 1);
                    }
                    __syncthreads();
                    const int32_t cnt = stg.rad.hist[tid];
                    int32_t inc = cnt;
                    #pragma unroll
                    for (int d = 1; d < 64; d <<= 1) { int32_t x = __shfl_up(inc, d, 64); if (lane >= d) inc += x; }
                    if (lane == 63) s_wsum[wave] = inc;
                    __syncthreads();
                    int32_t bw = 0;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) if (w < wave) bw += s_wsum[w];
                    const int32_t excl = bw + inc - cnt, incl = bw + inc;
                    if (excl < needed && incl >= needed) { s_m[1] = tid; s_m[2] = excl; }
                    __syncthreads();
                    const uint32_t cbin  = uint32_t(s_m[1]);
                    const int32_t  above = s_m[2];
                    if (above > 0) {
                        for (int i = tid; i < cc; i += 256) {
                            const float vf   = cv[i];
                            const uint32_t k = f32_to_desc_key(vf);
                            const bool hit   = ((k & pmask) == prefix) && (((k >> sh) & 0xFFu) < cbin);
                            const uint64_t mask = __ballot(hit);
                            if (mask) {
                                int base = 0;
                                if (lane == 0) base = atomicAdd(&s_m[0], __popcll(mask));
                                base = __shfl(base, 0, 64);
                                if (hit) {
                                    const int slot = base + __popcll(mask & ((1ULL << lane) - 1ULL));
                                    if (slot < 512) { s_val[slot] = vf; s_idx[slot] = ci[i]; }
                                }
                            }
                        }
                    }
                    __syncthreads();
                    prefix |= (cbin << sh);
                    pmask  |= (0xFFu << sh);
                    needed -= above;
                    if (needed <= 0) break;
                }
                if (needed > 0) {
                    uint32_t iprefix = 0u, ipmask = 0u;
                    int32_t  ineed   = needed;
                    for (int ipass = 0; ipass < 4; ++ipass) {
                        const int ishift = 24 - ipass * 8;
                        stg.rad.hist[tid] = 0;
                        __syncthreads();
                        for (int i = tid; i < cc; i += 256) {
                            if (f32_to_desc_key(cv[i]) == prefix) {
                                const uint32_t gi = uint32_t(ci[i]);
                                if ((gi & ipmask) == iprefix) atomicAdd(&stg.rad.hist[(gi >> ishift) & 0xFFu], 1);
                            }
                        }
                        __syncthreads();
                        const int32_t cnt = stg.rad.hist[tid];
                        int32_t inc = cnt;
                        #pragma unroll
                        for (int d = 1; d < 64; d <<= 1) { int32_t x = __shfl_up(inc, d, 64); if (lane >= d) inc += x; }
                        if (lane == 63) s_wsum[wave] = inc;
                        __syncthreads();
                        int32_t bw = 0;
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) if (w < wave) bw += s_wsum[w];
                        const int32_t excl = bw + inc - cnt, incl = bw + inc;
                        if (excl < ineed && incl >= ineed) { s_m[1] = tid; s_m[2] = excl; }
                        __syncthreads();
                        const uint32_t cbin  = uint32_t(s_m[1]);
                        const int32_t  above = s_m[2];
                        if (above > 0) {
                            for (int i = tid; i < cc; i += 256) {
                                float vf = 0.0f;
                                int32_t vi = -1;
                                bool hit = false;
                                vf = cv[i];
                                if (f32_to_desc_key(vf) == prefix) {
                                    vi = ci[i];
                                    const uint32_t gi = uint32_t(vi);
                                    hit = ((gi & ipmask) == iprefix) && (((gi >> ishift) & 0xFFu) < cbin);
                                }
                                const uint64_t mask = __ballot(hit);
                                if (mask) {
                                    int base = 0;
                                    if (lane == 0) base = atomicAdd(&s_m[0], __popcll(mask));
                                    base = __shfl(base, 0, 64);
                                    if (hit) {
                                        const int slot = base + __popcll(mask & ((1ULL << lane) - 1ULL));
                                        if (slot < 512) { s_val[slot] = vf; s_idx[slot] = vi; }
                                    }
                                }
                            }
                        }
                        __syncthreads();
                        iprefix |= (cbin << ishift);
                        ipmask  |= (0xFFu << ishift);
                        ineed   -= above;
                        if (ineed <= 0) break;
                    }
                    if (ineed > 0) {
                        for (int i = tid; i < cc; i += 256) {
                            const float   vf = cv[i];
                            const int32_t vi = ci[i];
                            const bool hit = (f32_to_desc_key(vf) == prefix) && (uint32_t(vi) == iprefix);
                            const uint64_t mask = __ballot(hit);
                            if (mask) {
                                int base = 0;
                                if (lane == 0) base = atomicAdd(&s_m[0], __popcll(mask));
                                base = __shfl(base, 0, 64);
                                if (hit) {
                                    const int slot = base + __popcll(mask & ((1ULL << lane) - 1ULL));
                                    if (slot < 512) { s_val[slot] = vf; s_idx[slot] = vi; }
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }
        }
    } else {
        // Rare adversarial overflow fallback: compact MFMA scan over k_comp_u4 (0 extra scalar Q VGPRs!)
        qsa_prepare_q_bf16_lds(qk_idx_bf16, q_norm_w, cos_sin, positions,
                               mrope_pos_3d, rope_delta_dev, gtok, wave, lane, stg.q[0]);
        for (int i = tid; i < 512; i += 256) { s_val[i] = kNegInf; s_idx[i] = -1; }
        if (tid == 0) s_m[0] = 0;
        __syncthreads();

        Bf16x4 a_fb[8];
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            if (n_col < 4) {
                const uint2 qw = *reinterpret_cast<const uint2*>(&stg.q[0][n_col * 128 + ks * 16 + k_grp * 4]);
                a_fb[ks] = __builtin_bit_cast(Bf16x4, qw);
            } else {
                const uint2 zu = make_uint2(0u, 0u);
                a_fb[ks] = __builtin_bit_cast(Bf16x4, zu);
            }
        }
        __syncthreads();

        const int ld_g0 = lane >> 4, ld_u4 = lane & 15;
        const int req = token_to_req_slot[gtok];
        const int32_t* bt_row = block_table + int64_t(req) * bt_stride;
        const int64_t  nblks  = (int64_t(nc) + kQsaGroupsPerKvBlock - 1) / kQsaGroupsPerKvBlock;

        float   min_val = kNegInf;
        int32_t min_idx = -1;
        int32_t cur_cnt = 0;
        int64_t b_iter  = 0;

        while (b_iter < nblks) {
            const int64_t room_blks = (512 - cur_cnt) / 16;
            const int64_t step_blks = (room_blks < (nblks - b_iter)) ? room_blks : (nblks - b_iter);
            const int64_t end_blk   = b_iter + step_blks;

            for (int64_t blk = b_iter + wave; blk < end_blk; blk += 4) {
                const int32_t phys_blk = bt_row[blk];
                if (phys_blk < 0) continue;
                const int64_t g0   = blk * kQsaGroupsPerKvBlock;
                const uint4* k_blk = k_comp_u4 + int64_t(phys_blk) * (kQsaGroupsPerKvBlock * 16);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int gi = p * 4 + ld_g0;
                    stg.k_u4[wave][gi][ld_u4 ^ (gi & 15)] = k_blk[gi * 16 + ld_u4];
                }
                asm volatile("" ::: "memory");

                Float4 acc = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int ks = 0; ks < 8; ks += 2) {
                    const uint2 kw0 = stg.k_u2[wave][n_col][((ks + 0) * 4 + k_grp) ^ ((n_col & 15) << 1)];
                    const uint2 kw1 = stg.k_u2[wave][n_col][((ks + 1) * 4 + k_grp) ^ ((n_col & 15) << 1)];
                    acc = mfma_bf16_k32_pair(a_fb[ks], a_fb[ks + 1],
                                             __builtin_bit_cast(Bf16x4, kw0), __builtin_bit_cast(Bf16x4, kw1), acc);
                }

                float sc = kNegInf; int32_t g32 = -1; bool beat = false;
                const int64_t g = g0 + n_col;
                if (k_grp == 0 && g < nc) {
                    sc   = (fmaxf(0.f, acc[0]) + fmaxf(0.f, acc[1]) + fmaxf(0.f, acc[2]) + fmaxf(0.f, acc[3])) * kInvSqrt128;
                    g32  = int32_t(g);
                    beat = score_gt(sc, g32, min_val, min_idx);
                }
                const uint32_t bm = uint32_t(__ballot(beat) & 0xFFFFULL);
                if (bm) {
                    int base = 0;
                    if (lane == 0) base = atomicAdd(&s_m[0], __popc(bm));
                    base = __shfl(base, 0, 64);
                    if (beat) {
                        const int slot = base + __popc(bm & ((1u << n_col) - 1u));
                        s_bv[512 + slot] = sc;
                        s_bi[512 + slot] = g32;
                    }
                }
            }

            b_iter = end_blk;
            __syncthreads();
            cur_cnt = s_m[0];
            __syncthreads();
            if (cur_cnt >= 256 || (b_iter >= nblks && cur_cnt > 0)) {
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int i = tid + p * 256;
                    s_bv[i] = s_val[i]; s_bi[i] = s_idx[i];
                }
                __syncthreads();
                lds_radix_select_top512_fast(s_bv, s_bi, 512 + cur_cnt, s_val, s_idx,
                                             stg.rad.hist, stg.rad.cut_v, stg.rad.cut_i, s_m, s_wsum, tid);
                min_val = s_val[511];
                min_idx = s_idx[511];
                if (tid == 0) s_m[0] = 0;
                cur_cnt = 0;
                __syncthreads();
            }
        }
    }

    // 6-barrier wave-local sort -> bit-exact descending order!
    bitonic_sort_512_desc_fast(s_val, s_idx, tid);

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int c    = tid + pass * 256;
        const int g    = s_idx[c];
        const int base = (g >= 0) ? (g * 4) : -1;
        out_row[c * 4 + 0] = (g >= 0) ? (base + 0) : -1;
        out_row[c * 4 + 1] = (g >= 0) ? (base + 1) : -1;
        out_row[c * 4 + 2] = (g >= 0) ? (base + 2) : -1;
        out_row[c * 4 + 3] = (g >= 0) ? (base + 3) : -1;
    }
    if (tid < 3) {
        const int64_t tail_pos = int64_t(nc) * 4 + tid;
        out_row[2048 + tid] = (tail_pos <= pos) ? int32_t(tail_pos) : -1;
    }
}

// ============================================================================
// 3B-PF. Fused 32-Tok/CTA Zero-Score-Write MFMA QSA Prefill Select-Top512!
//        - 32x K-cache reuse across 32 query tokens (128 Q-heads per CTA!),
//          24.5 KiB LDS (Pass 1) / 8.5 KiB LDS (Pass 3) -> 2 CTAs/CU, 0 spills!
//        - Double-buffered 2-block K loads hidden behind 32 MFMAs/wave!
//        - Just 4 launches total for T=4096 (0 rocBLAS, 0 gather_k_tile, 0 score writes)!
// ============================================================================
template <bool FILTER_PASS>
__global__ __launch_bounds__(256, 2)
void qsa_prefill_mfma_32tok_kernel(
    const uint16_t* __restrict__ qk_idx_bf16,
    const uint16_t* __restrict__ q_norm_w,
    const float*    __restrict__ cos_sin,
    const int64_t*  __restrict__ positions,
    const int64_t*  __restrict__ mrope_pos_3d,
    const int64_t*  __restrict__ rope_delta_dev,
    const int32_t*  __restrict__ token_to_req_slot,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const uint4*    __restrict__ k_comp_u4,
    void*                        split_scratch,
    [[maybe_unused]] int32_t* __restrict__ out_topk_indices,
    int32_t                      tok_offset,
    int32_t                      chunk_tokens,
    int32_t                      ctas_per_grp
) {
    [[maybe_unused]] constexpr int kBins = 256;
    constexpr float kInvSqrt128 = 0.08838834764831845f;

    const QsaPrefillLayout L = make_qsa_prefill_layout(split_scratch, chunk_tokens);
    const int cta_id   = int(blockIdx.x);
    const int loc_base = int(blockIdx.y) * 32;
    const int grp_nt   = ((chunk_tokens - loc_base) < 32) ? (chunk_tokens - loc_base) : 32;
    if (grp_nt <= 0) return;

    const int tid   = int(threadIdx.x);
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int n_col = lane & 15;
    const int k_grp = lane >> 4;
    const int ld_g  = tid >> 4; // 0..15 (16 groups in 1 KV block)
    const int ld_u4 = tid & 15; // 0..15 (16 uint4s = 128 BF16s)

    union PrefillKqLds {
        uint4    k_u4[32][16];  // 8,192 B (2 KV blocks, XOR-swizzled!)
        uint2    k_u2[32][32];  // 8,192 B
        uint16_t q[4][4 * 128]; // 4,096 B (1 token per wave for zero-barrier Q prep!)
    };
    alignas(16) __shared__ PrefillKqLds s_kq;
    [[maybe_unused]] __shared__ uint32_t s_hist_u32[FILTER_PASS ? 1 : 32][FILTER_PASS ? 1 : 128]; // 16,384 B in P1, 4 B in P3!
    __shared__ int32_t  s_reqs[32];
    __shared__ int64_t  s_ncomp[32];
    __shared__ int64_t  s_max_ncomp;
    __shared__ int32_t  s_same_req;
    [[maybe_unused]] __shared__ int32_t s_ea[FILTER_PASS ? 32 : 1];
    [[maybe_unused]] __shared__ int32_t s_cc[FILTER_PASS ? 32 : 1];
    [[maybe_unused]] __shared__ int32_t s_ovf[FILTER_PASS ? 32 : 1];

    if constexpr (!FILTER_PASS) {
        for (int i = tid; i < 32 * 128; i += 256) (&s_hist_u32[0][0])[i] = 0u;
    } else {
        if (tid < 32) { s_ea[tid] = 0; s_cc[tid] = 0; s_ovf[tid] = 0; }
    }

    const int64_t max_grps_bt = int64_t(bt_stride) * kQsaGroupsPerKvBlock;
    if (tid == 0) {
        int64_t mnc = 0;
        const int32_t r0 = token_to_req_slot[tok_offset + loc_base];
        int32_t sr = (r0 >= 0) ? 1 : 0;
        for (int t = 0; t < 32; ++t) {
            if (t < grp_nt) {
                const int gtok  = tok_offset + loc_base + t;
                const int32_t r = token_to_req_slot[gtok];
                const int64_t p = positions[gtok];
                int64_t nc = (p >= 0) ? ((p + 1) / 4) : 0;
                if (nc > max_grps_bt) nc = max_grps_bt;
                s_reqs[t]  = r;
                s_ncomp[t] = nc;
                if (nc > mnc) mnc = nc;
                if (r != r0 || r < 0) sr = 0;
            } else {
                s_reqs[t]  = -1;
                s_ncomp[t] = 0;
            }
        }
        s_max_ncomp = mnc;
        s_same_req  = sr;
    }
    __syncthreads();

    const int64_t max_ncomp = s_max_ncomp;
    if (max_ncomp <= 512) return;

    const int m_dt   = n_col >> 2;
    const int m_head = n_col & 3;

    auto load_4tok_q = [&](int dt_base, Bf16x4 a_out[8]) {
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint2 zu = make_uint2(0u, 0u);
            a_out[ks] = __builtin_bit_cast(Bf16x4, zu);
        }
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int t_loc = wave * 8 + dt_base + d;
            if (t_loc < grp_nt && s_ncomp[t_loc] > 512) {
                const int gtok = tok_offset + loc_base + t_loc;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const uint16_t* q_src = qk_idx_bf16 + int64_t(gtok) * 640 + h * 128;
                    const float x0 = bf16_to_f32(q_src[lane]);
                    const float x1 = bf16_to_f32(q_src[lane + 64]);
                    const float sq = wave64_sum_dpp(x0 * x0 + x1 * x1);
                    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + kRmsNormEps);
                    const uint16_t b0 = f32_to_bf16_rne(x0 * inv_rms * (1.0f + bf16_to_f32(q_norm_w[lane])));
                    const uint16_t b1 = f32_to_bf16_rne(x1 * inv_rms * (1.0f + bf16_to_f32(q_norm_w[lane + 64])));
                    const float rot0 = apply_qsa_q_rope64_wave64(
                        bf16_to_f32(b0), cos_sin, positions, mrope_pos_3d, rope_delta_dev, gtok, lane);
                    s_kq.q[wave][h * 128 + lane]      = f32_to_bf16_rne(rot0);
                    s_kq.q[wave][h * 128 + lane + 64] = b1;
                }
                asm volatile("" ::: "memory");
                if (m_dt == d) {
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const uint2 qw = *reinterpret_cast<const uint2*>(
                            &s_kq.q[wave][m_head * 128 + ks * 16 + k_grp * 4]);
                        a_out[ks] = __builtin_bit_cast(Bf16x4, qw);
                    }
                }
                asm volatile("" ::: "memory");
            }
        }
    };

    auto load_blk_pair = [&](const int32_t* bt_row, int64_t num_blks, int64_t bp,
                             int32_t& p0, int32_t& p1, U32x4& kv0, U32x4& kv1) {
        const int64_t blk0 = bp * 2;
        const int64_t blk1 = blk0 + 1;
        p0 = (blk0 < num_blks) ? bt_row[blk0] : -1;
        p1 = (blk1 < num_blks) ? bt_row[blk1] : -1;
        if (p0 >= 0) {
            const U32x4* kb = reinterpret_cast<const U32x4*>(k_comp_u4 + int64_t(p0) * (kQsaGroupsPerKvBlock * 16));
            kv0 = load_kv_opt<FILTER_PASS>(kb + ld_g * 16 + ld_u4);
        }
        if (p1 >= 0) {
            const U32x4* kb = reinterpret_cast<const U32x4*>(k_comp_u4 + int64_t(p1) * (kQsaGroupsPerKvBlock * 16));
            kv1 = load_kv_opt<FILTER_PASS>(kb + ld_g * 16 + ld_u4);
        }
    };

    if (s_same_req) {
        Bf16x4 a0[8], a1[8];
        load_4tok_q(0, a0);
        load_4tok_q(4, a1);
        __syncthreads();

        const int my_t0 = wave * 8 + k_grp;
        const int my_t1 = my_t0 + 4;
        const int64_t nc0 = (my_t0 < grp_nt) ? s_ncomp[my_t0] : 0;
        const int64_t nc1 = (my_t1 < grp_nt) ? s_ncomp[my_t1] : 0;
        const bool act0   = (my_t0 < grp_nt) && (nc0 > 512);
        const bool act1   = (my_t1 < grp_nt) && (nc1 > 512);

        [[maybe_unused]] const uint32_t cb0 = (FILTER_PASS && act0) ? uint32_t(L.g_meta[loc_base + my_t0].cut_bin) : 0u;
        [[maybe_unused]] const uint32_t cb1 = (FILTER_PASS && act1) ? uint32_t(L.g_meta[loc_base + my_t1].cut_bin) : 0u;
        [[maybe_unused]] const bool single_cta = (ctas_per_grp == 1);

        const int32_t* bt_row   = block_table + int64_t(s_reqs[0]) * bt_stride;
        const int64_t  num_blks = (max_ncomp + kQsaGroupsPerKvBlock - 1) / kQsaGroupsPerKvBlock;
        const int64_t  num_bp   = (num_blks + 1) / 2;

        int64_t bp = cta_id;
        int32_t p0 = -1, p1 = -1;
        U32x4 kv0{}, kv1{};
        if (bp < num_bp) load_blk_pair(bt_row, num_blks, bp, p0, p1, kv0, kv1);

        while (bp < num_bp) {
            const int64_t nxt_bp = bp + ctas_per_grp;
            int32_t np0 = -1, np1 = -1;
            const int swz_ld = ld_u4 ^ (ld_g & 15);
            if (p0 >= 0) *reinterpret_cast<U32x4*>(&s_kq.k_u4[ld_g     ][swz_ld]) = kv0;
            if (p1 >= 0) *reinterpret_cast<U32x4*>(&s_kq.k_u4[ld_g + 16][swz_ld]) = kv1;
            __syncthreads();

            if (nxt_bp < num_bp) load_blk_pair(bt_row, num_blks, nxt_bp, np0, np1, kv0, kv1);

            Float4 acc00 = {0,0,0,0}, acc10 = {0,0,0,0}, acc01 = {0,0,0,0}, acc11 = {0,0,0,0};
            if (p0 >= 0 && p1 >= 0) {
                #pragma unroll
                for (int ks = 0; ks < 8; ks += 2) {
                    const int c0 = ((ks + 0) * 4 + k_grp) ^ ((n_col & 15) << 1);
                    const int c1 = ((ks + 1) * 4 + k_grp) ^ ((n_col & 15) << 1);
                    const Bf16x4 kb0_0 = __builtin_bit_cast(Bf16x4, s_kq.k_u2[n_col     ][c0]);
                    const Bf16x4 kb0_1 = __builtin_bit_cast(Bf16x4, s_kq.k_u2[n_col     ][c1]);
                    const Bf16x4 kb1_0 = __builtin_bit_cast(Bf16x4, s_kq.k_u2[n_col + 16][c0]);
                    const Bf16x4 kb1_1 = __builtin_bit_cast(Bf16x4, s_kq.k_u2[n_col + 16][c1]);
                    acc00 = mfma_bf16_k32_pair(a0[ks], a0[ks + 1], kb0_0, kb0_1, acc00);
                    acc10 = mfma_bf16_k32_pair(a1[ks], a1[ks + 1], kb0_0, kb0_1, acc10);
                    acc01 = mfma_bf16_k32_pair(a0[ks], a0[ks + 1], kb1_0, kb1_1, acc01);
                    acc11 = mfma_bf16_k32_pair(a1[ks], a1[ks + 1], kb1_0, kb1_1, acc11);
                }
            } else if (p0 >= 0) {
                #pragma unroll
                for (int ks = 0; ks < 8; ks += 2) {
                    const int c0 = ((ks + 0) * 4 + k_grp) ^ ((n_col & 15) << 1);
                    const int c1 = ((ks + 1) * 4 + k_grp) ^ ((n_col & 15) << 1);
                    const Bf16x4 kb0_0 = __builtin_bit_cast(Bf16x4, s_kq.k_u2[n_col][c0]);
                    const Bf16x4 kb0_1 = __builtin_bit_cast(Bf16x4, s_kq.k_u2[n_col][c1]);
                    acc00 = mfma_bf16_k32_pair(a0[ks], a0[ks + 1], kb0_0, kb0_1, acc00);
                    acc10 = mfma_bf16_k32_pair(a1[ks], a1[ks + 1], kb0_0, kb0_1, acc10);
                }
            } else if (p1 >= 0) {
                #pragma unroll
                for (int ks = 0; ks < 8; ks += 2) {
                    const int c0 = ((ks + 0) * 4 + k_grp) ^ ((n_col & 15) << 1);
                    const int c1 = ((ks + 1) * 4 + k_grp) ^ ((n_col & 15) << 1);
                    const Bf16x4 kb1_0 = __builtin_bit_cast(Bf16x4, s_kq.k_u2[n_col + 16][c0]);
                    const Bf16x4 kb1_1 = __builtin_bit_cast(Bf16x4, s_kq.k_u2[n_col + 16][c1]);
                    acc01 = mfma_bf16_k32_pair(a0[ks], a0[ks + 1], kb1_0, kb1_1, acc01);
                    acc11 = mfma_bf16_k32_pair(a1[ks], a1[ks + 1], kb1_0, kb1_1, acc11);
                }
            }

            const int64_t g0 = (bp * 2) * kQsaGroupsPerKvBlock + n_col;
            const int64_t g1 = g0 + kQsaGroupsPerKvBlock;

            if constexpr (!FILTER_PASS) {
                if (p0 >= 0) {
                    if (act0 && g0 < nc0) {
                        const float sc = (fmaxf(0.f, acc00[0]) + fmaxf(0.f, acc00[1]) +
                                          fmaxf(0.f, acc00[2]) + fmaxf(0.f, acc00[3])) * kInvSqrt128;
                        const uint32_t b = bin8_qsa(f32_to_desc_key(sc));
                        atomicAdd(&s_hist_u32[my_t0][b >> 1], (b & 1u) ? 0x10000u : 1u);
                    }
                    if (act1 && g0 < nc1) {
                        const float sc = (fmaxf(0.f, acc10[0]) + fmaxf(0.f, acc10[1]) +
                                          fmaxf(0.f, acc10[2]) + fmaxf(0.f, acc10[3])) * kInvSqrt128;
                        const uint32_t b = bin8_qsa(f32_to_desc_key(sc));
                        atomicAdd(&s_hist_u32[my_t1][b >> 1], (b & 1u) ? 0x10000u : 1u);
                    }
                }
                if (p1 >= 0) {
                    if (act0 && g1 < nc0) {
                        const float sc = (fmaxf(0.f, acc01[0]) + fmaxf(0.f, acc01[1]) +
                                          fmaxf(0.f, acc01[2]) + fmaxf(0.f, acc01[3])) * kInvSqrt128;
                        const uint32_t b = bin8_qsa(f32_to_desc_key(sc));
                        atomicAdd(&s_hist_u32[my_t0][b >> 1], (b & 1u) ? 0x10000u : 1u);
                    }
                    if (act1 && g1 < nc1) {
                        const float sc = (fmaxf(0.f, acc11[0]) + fmaxf(0.f, acc11[1]) +
                                          fmaxf(0.f, acc11[2]) + fmaxf(0.f, acc11[3])) * kInvSqrt128;
                        const uint32_t b = bin8_qsa(f32_to_desc_key(sc));
                        atomicAdd(&s_hist_u32[my_t1][b >> 1], (b & 1u) ? 0x10000u : 1u);
                    }
                }
            } else {
                auto emit_p3 = [&](int t_loc, bool act, int64_t my_nc, uint32_t my_cb, int64_t g, const Float4& acc) {
                    float sc = 0.0f;
                    bool is_above = false, is_cut = false;
                    if (act && g < my_nc) {
                        sc = (fmaxf(0.0f, acc[0]) + fmaxf(0.0f, acc[1]) +
                              fmaxf(0.0f, acc[2]) + fmaxf(0.0f, acc[3])) * kInvSqrt128;
                        const uint32_t bin = bin8_qsa(f32_to_desc_key(sc));
                        is_above = (bin < my_cb);
                        is_cut   = (bin == my_cb);
                    }
                    const uint32_t grp_shift = uint32_t(k_grp * 16);
                    const uint32_t amask16   = uint32_t((__ballot(is_above) >> grp_shift) & 0xFFFFu);
                    if (amask16) {
                        int base = 0;
                        if (n_col == 0) {
                            base = single_cta
                                ? atomicAdd(&s_ea[t_loc], __popc(amask16))
                                : atomicAdd(&L.g_meta[loc_base + t_loc].emit_above, __popc(amask16));
                        }
                        base = __shfl(base, k_grp * 16, 64);
                        if (is_above) {
                            const int slot = base + __popc(amask16 & ((1u << n_col) - 1u));
                            if (slot < 512) {
                                int32_t* out_r = out_topk_indices + int64_t(tok_offset + loc_base + t_loc) * 2051;
                                reinterpret_cast<float*>(out_r)[slot] = sc;
                                out_r[512 + slot] = int32_t(g);
                            }
                        }
                    }
                    const uint32_t cmask16 = uint32_t((__ballot(is_cut) >> grp_shift) & 0xFFFFu);
                    if (cmask16) {
                        const int ccnt = __popc(cmask16);
                        int base = 0;
                        if (n_col == 0) {
                            base = single_cta
                                ? atomicAdd(&s_cc[t_loc], ccnt)
                                : atomicAdd(&L.g_meta[loc_base + t_loc].cand_cnt, ccnt);
                        }
                        base = __shfl(base, k_grp * 16, 64);
                        if (base + ccnt <= L.max_cand) {
                            if (is_cut) {
                                const int slot = base + __popc(cmask16 & ((1u << n_col) - 1u));
                                const int64_t cbase = int64_t(loc_base + t_loc) * L.max_cand;
                                L.g_cand_val[cbase + slot] = sc;
                                L.g_cand_idx[cbase + slot] = int32_t(g);
                            }
                        } else if (n_col == 0) {
                            if (single_cta) s_ovf[t_loc] = 1;
                            else            L.g_meta[loc_base + t_loc].overflow = 1;
                        }
                    }
                };
                if (p0 >= 0) {
                    emit_p3(my_t0, act0, nc0, cb0, g0, acc00);
                    emit_p3(my_t1, act1, nc1, cb1, g0, acc10);
                }
                if (p1 >= 0) {
                    emit_p3(my_t0, act0, nc0, cb0, g1, acc01);
                    emit_p3(my_t1, act1, nc1, cb1, g1, acc11);
                }
            }

            if (nxt_bp >= num_bp) break;
            __syncthreads();
            bp = nxt_bp;
            p0 = np0;
            p1 = np1;
        }
    } else {
        // Multi-request ragged boundary fallback (exact per-token loop)
        for (int t = 0; t < grp_nt; ++t) {
            const int64_t nc  = s_ncomp[t];
            const int32_t req = s_reqs[t];
            if (nc <= 512 || req < 0) continue;
            const int gtok = tok_offset + loc_base + t;

            qsa_prepare_q_bf16_lds(qk_idx_bf16, q_norm_w, cos_sin, positions,
                                   mrope_pos_3d, rope_delta_dev, gtok, wave, lane, s_kq.q[0]);
            __syncthreads();

            Bf16x4 a_reg[8];
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                if (n_col < 4) {
                    const uint2 qw = *reinterpret_cast<const uint2*>(&s_kq.q[0][n_col * 128 + ks * 16 + k_grp * 4]);
                    a_reg[ks] = __builtin_bit_cast(Bf16x4, qw);
                } else {
                    const uint2 zu = make_uint2(0u, 0u);
                    a_reg[ks] = __builtin_bit_cast(Bf16x4, zu);
                }
            }
            __syncthreads();

            [[maybe_unused]] const uint32_t my_cb      = FILTER_PASS ? uint32_t(L.g_meta[loc_base + t].cut_bin) : 0u;
            [[maybe_unused]] const bool     single_cta = (ctas_per_grp == 1);
            const int32_t* bt_row   = block_table + int64_t(req) * bt_stride;
            const int64_t  num_blks = (nc + kQsaGroupsPerKvBlock - 1) / kQsaGroupsPerKvBlock;
            const int64_t  num_bp   = (num_blks + 1) / 2;

            for (int64_t bp = cta_id; bp < num_bp; bp += ctas_per_grp) {
                int32_t p0 = -1, p1 = -1;
                U32x4 kv0{}, kv1{};
                load_blk_pair(bt_row, num_blks, bp, p0, p1, kv0, kv1);
                const int swz_ld = ld_u4 ^ (ld_g & 15);
                if (p0 >= 0) *reinterpret_cast<U32x4*>(&s_kq.k_u4[ld_g     ][swz_ld]) = kv0;
                if (p1 >= 0) *reinterpret_cast<U32x4*>(&s_kq.k_u4[ld_g + 16][swz_ld]) = kv1;
                __syncthreads();

                if (wave < 2) {
                    const int32_t my_p = (wave == 0) ? p0 : p1;
                    if (my_p >= 0) {
                        const int r_off = wave * 16;
                        Float4 acc = {0,0,0,0};
                        #pragma unroll
                        for (int ks = 0; ks < 8; ks += 2) {
                            const int c0 = ((ks + 0) * 4 + k_grp) ^ ((n_col & 15) << 1);
                            const int c1 = ((ks + 1) * 4 + k_grp) ^ ((n_col & 15) << 1);
                            acc = mfma_bf16_k32_pair(
                                a_reg[ks], a_reg[ks + 1],
                                __builtin_bit_cast(Bf16x4, s_kq.k_u2[r_off + n_col][c0]),
                                __builtin_bit_cast(Bf16x4, s_kq.k_u2[r_off + n_col][c1]), acc);
                        }
                        const int64_t g = (bp * 2 + wave) * kQsaGroupsPerKvBlock + n_col;
                        if constexpr (!FILTER_PASS) {
                            if (k_grp == 0 && g < nc) {
                                const float sc = (fmaxf(0.f, acc[0]) + fmaxf(0.f, acc[1]) +
                                                  fmaxf(0.f, acc[2]) + fmaxf(0.f, acc[3])) * kInvSqrt128;
                                const uint32_t b = bin8_qsa(f32_to_desc_key(sc));
                                atomicAdd(&s_hist_u32[t][b >> 1], (b & 1u) ? 0x10000u : 1u);
                            }
                        } else {
                            float sc = 0.0f;
                            bool is_above = false, is_cut = false;
                            if (k_grp == 0 && g < nc) {
                                sc = (fmaxf(0.f, acc[0]) + fmaxf(0.f, acc[1]) +
                                      fmaxf(0.f, acc[2]) + fmaxf(0.f, acc[3])) * kInvSqrt128;
                                const uint32_t bin = bin8_qsa(f32_to_desc_key(sc));
                                is_above = (bin < my_cb);
                                is_cut   = (bin == my_cb);
                            }
                            const uint32_t amask16 = uint32_t(__ballot(is_above) & 0xFFFFULL);
                            if (amask16) {
                                int base = 0;
                                if (lane == 0) {
                                    base = single_cta
                                        ? atomicAdd(&s_ea[t], __popc(amask16))
                                        : atomicAdd(&L.g_meta[loc_base + t].emit_above, __popc(amask16));
                                }
                                base = __shfl(base, 0, 64);
                                if (is_above) {
                                    const int slot = base + __popc(amask16 & ((1u << n_col) - 1u));
                                    if (slot < 512) {
                                        int32_t* out_r = out_topk_indices + int64_t(gtok) * 2051;
                                        reinterpret_cast<float*>(out_r)[slot] = sc;
                                        out_r[512 + slot] = int32_t(g);
                                    }
                                }
                            }
                            const uint32_t cmask16 = uint32_t(__ballot(is_cut) & 0xFFFFULL);
                            if (cmask16) {
                                const int ccnt = __popc(cmask16);
                                int base = 0;
                                if (lane == 0) {
                                    base = single_cta
                                        ? atomicAdd(&s_cc[t], ccnt)
                                        : atomicAdd(&L.g_meta[loc_base + t].cand_cnt, ccnt);
                                }
                                base = __shfl(base, 0, 64);
                                if (base + ccnt <= L.max_cand) {
                                    if (is_cut) {
                                        const int slot = base + __popc(cmask16 & ((1u << n_col) - 1u));
                                        const int64_t cbase = int64_t(loc_base + t) * L.max_cand;
                                        L.g_cand_val[cbase + slot] = sc;
                                        L.g_cand_idx[cbase + slot] = int32_t(g);
                                    }
                                } else if (lane == 0) {
                                    if (single_cta) s_ovf[t] = 1;
                                    else            L.g_meta[loc_base + t].overflow = 1;
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    __syncthreads();
    if constexpr (!FILTER_PASS) {
        for (int t = 0; t < grp_nt; ++t) {
            if (s_ncomp[t] <= 512 || s_reqs[t] < 0) continue;
            int32_t* gh = L.g_hist + int64_t(loc_base + t) * kBins;
            if (tid < 128) {
                const uint32_t pk = s_hist_u32[t][tid];
                const int32_t  c0 = int32_t(pk & 0xFFFFu);
                const int32_t  c1 = int32_t(pk >> 16);
                if (ctas_per_grp == 1) {
                    gh[2 * tid + 0] = c0;
                    gh[2 * tid + 1] = c1;
                } else {
                    if (c0 > 0) atomicAdd(&gh[2 * tid + 0], c0);
                    if (c1 > 0) atomicAdd(&gh[2 * tid + 1], c1);
                }
            }
        }
    } else {
        if (ctas_per_grp == 1 && tid < grp_nt) {
            if (s_ncomp[tid] > 512 && s_reqs[tid] >= 0) {
                L.g_meta[loc_base + tid].emit_above = s_ea[tid];
                L.g_meta[loc_base + tid].cand_cnt   = s_cc[tid];
                L.g_meta[loc_base + tid].overflow   = s_ovf[tid];
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void qsa_prefill_cut_kernel(
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ token_to_req_slot,
    int32_t                     bt_stride,
    void*                       split_scratch,
    int32_t*       __restrict__ out_topk_indices,
    int32_t                     tok_offset,
    int32_t                     chunk_tokens
) {
    constexpr int kBins = 256;
    const QsaPrefillLayout L = make_qsa_prefill_layout(split_scratch, chunk_tokens);

    const int loc_tok = int(blockIdx.x);
    const int gtok    = tok_offset + loc_tok;
    const int tid     = int(threadIdx.x);
    const int wave    = tid >> 6;
    const int lane    = tid & 63;

    const int64_t pos = positions[gtok];
    int64_t nc = (pos >= 0) ? ((pos + 1) / 4) : 0;
    const int64_t max_grps_bt = int64_t(bt_stride) * kQsaGroupsPerKvBlock;
    if (nc > max_grps_bt) nc = max_grps_bt;

    int32_t* out_row = out_topk_indices + int64_t(gtok) * 2051;
    if (nc <= 512) {
        const int valid_toks = int(nc * 4);
        for (int i = tid; i < 2048; i += 256) out_row[i] = (i < valid_toks) ? i : -1;
        if (tid < 3) {
            const int64_t tail_pos = nc * 4 + tid;
            out_row[2048 + tid] = (tail_pos <= pos) ? int32_t(tail_pos) : -1;
        }
        if (tid == 0) L.g_meta[loc_tok] = {0, 0, 0, 0, 0, 0, int32_t(nc), 0};
        return;
    }
    if (token_to_req_slot[gtok] < 0) {
        for (int i = tid; i < 2051; i += 256) out_row[i] = -1;
        if (tid == 0) L.g_meta[loc_tok] = {0, 0, 0, 0, 0, 0, 0, 0};
        return;
    }

    const int32_t cnt = L.g_hist[int64_t(loc_tok) * kBins + tid];
    int32_t inc = cnt;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        const int32_t x = __shfl_up(inc, d, 64);
        if (lane >= d) inc += x;
    }
    __shared__ int32_t s_wsum[4];
    __shared__ int32_t s_cut[2];
    if (lane == 63) s_wsum[wave] = inc;
    if (tid == 0) { s_cut[0] = kBins; s_cut[1] = 0; }
    __syncthreads();

    int32_t bw = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) if (w < wave) bw += s_wsum[w];
    const int32_t excl = bw + inc - cnt;
    const int32_t incl = bw + inc;
    if (excl < 512 && incl >= 512) {
        s_cut[0] = tid;
        s_cut[1] = excl;
    }
    __syncthreads();

    if (tid == 0) {
        const int32_t cbin = s_cut[0];
        const int32_t ab   = s_cut[1];
        L.g_meta[loc_tok] = {cbin, ab, 512 - ab, 0, 0, 0, int32_t(nc), 0};
    }
}

__global__ __launch_bounds__(256, 2)
void qsa_prefill_finalize_kernel(
    const uint16_t* __restrict__ qk_idx_bf16,
    const uint16_t* __restrict__ q_norm_w,
    const float*    __restrict__ cos_sin,
    const int64_t*  __restrict__ positions,
    const int64_t*  __restrict__ mrope_pos_3d,
    const int64_t*  __restrict__ rope_delta_dev,
    const int32_t*  __restrict__ token_to_req_slot,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const uint4*    __restrict__ k_comp_u4,
    void*                        split_scratch,
    int32_t*        __restrict__ out_topk_indices,
    int32_t                      tok_offset,
    int32_t                      chunk_tokens
) {
    const QsaPrefillLayout L = make_qsa_prefill_layout(split_scratch, chunk_tokens);
    const int loc_tok = int(blockIdx.x);
    const int gtok    = tok_offset + loc_tok;
    const int tid     = int(threadIdx.x);

    alignas(16) __shared__ QsaFinStageLds stg;
    __shared__ float   s_val[512];
    __shared__ int32_t s_idx[512];
    __shared__ float   s_bv[1024];
    __shared__ int32_t s_bi[1024];
    __shared__ int32_t s_m[8];
    __shared__ int32_t s_wsum[4];

    qsa_finalize_1tok_device(
        qk_idx_bf16, q_norm_w, cos_sin, positions, mrope_pos_3d, rope_delta_dev,
        token_to_req_slot, block_table, bt_stride, k_comp_u4,
        &L.g_meta[loc_tok],
        L.g_cand_val + int64_t(loc_tok) * L.max_cand,
        L.g_cand_idx + int64_t(loc_tok) * L.max_cand,
        out_topk_indices + int64_t(gtok) * 2051,
        gtok, stg, s_val, s_idx, s_bv, s_bi, s_m, s_wsum, tid);
}

__global__ __launch_bounds__(256, 2)
void qsa_paged_select_decode_fallback_kernel(
    const uint16_t* __restrict__ qk_idx_bf16,
    const uint16_t* __restrict__ q_norm_w,
    const float*    __restrict__ cos_sin,
    const int64_t*  __restrict__ positions,
    const int64_t*  __restrict__ mrope_pos_3d,
    const int64_t*  __restrict__ rope_delta_dev,
    const int32_t*  __restrict__ token_to_req_slot,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const uint4*    __restrict__ k_comp_u4,
    int32_t*        __restrict__ out_topk_indices
) {
    constexpr float kNegInf     = -__builtin_inff();
    constexpr float kInvSqrt128 = 0.08838834764831845f;

    const int tok   = int(blockIdx.x);
    const int tid   = int(threadIdx.x);
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int n_col = lane & 15;
    const int k_grp = lane >> 4;

    const int64_t pos = positions[tok];
    int64_t nc = (pos >= 0) ? ((pos + 1) / 4) : 0;
    const int64_t max_grps_bt = int64_t(bt_stride) * kQsaGroupsPerKvBlock;
    if (nc > max_grps_bt) nc = max_grps_bt;

    int32_t* out_row = out_topk_indices + int64_t(tok) * 2051;
    if (nc <= 512) {
        const int valid_toks = int(nc * 4);
        for (int i = tid; i < 2048; i += 256) out_row[i] = (i < valid_toks) ? i : -1;
        if (tid < 3) {
            const int64_t tail_pos = nc * 4 + tid;
            out_row[2048 + tid] = (tail_pos <= pos) ? int32_t(tail_pos) : -1;
        }
        return;
    }

    const int req = token_to_req_slot[tok];
    if (req < 0) return;

    // Union s_kq (16 KiB) with s_radix (8 KiB) -> total LDS = 28.5 KiB (2 CTAs/CU!)
    union FbStage {
        uint4    k_u4[4][16][16];
        uint2    k_u2[4][16][32];
        uint16_t q[4 * 128];
        struct {
            int32_t hist[1024];
            float   cut_v[512];
            int32_t cut_i[512];
        } rad;
    };
    alignas(16) __shared__ FbStage stg;
    __shared__ float    s_top_v[512];
    __shared__ int32_t  s_top_i[512];
    __shared__ float    s_buf_v[1024];
    __shared__ int32_t  s_buf_i[1024];
    __shared__ int32_t  s_m[8];
    __shared__ int32_t  s_wsum[4];

    qsa_prepare_q_bf16_lds(qk_idx_bf16, q_norm_w, cos_sin, positions,
                           mrope_pos_3d, rope_delta_dev, tok, wave, lane, stg.q);
    for (int i = tid; i < 512; i += 256) { s_top_v[i] = kNegInf; s_top_i[i] = -1; }
    if (tid == 0) s_m[0] = 0;
    __syncthreads();

    Bf16x4 a_reg[8];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        if (n_col < 4) {
            const uint2 qw = *reinterpret_cast<const uint2*>(&stg.q[n_col * 128 + ks * 16 + k_grp * 4]);
            a_reg[ks] = __builtin_bit_cast(Bf16x4, qw);
        } else {
            const uint2 zu = make_uint2(0u, 0u);
            a_reg[ks] = __builtin_bit_cast(Bf16x4, zu);
        }
    }
    __syncthreads();

    const int ld_g0 = lane >> 4, ld_u4 = lane & 15;
    const int32_t* bt_row = block_table + int64_t(req) * bt_stride;
    const int64_t nblks   = (nc + kQsaGroupsPerKvBlock - 1) / kQsaGroupsPerKvBlock;

    float   min_val = kNegInf;
    int32_t min_idx = -1;
    int32_t cur_cnt = 0;
    int64_t b_iter  = 0;

    while (b_iter < nblks) {
        const int64_t room_blks = (512 - cur_cnt) / 16;
        const int64_t step_blks = (room_blks < (nblks - b_iter)) ? room_blks : (nblks - b_iter);
        const int64_t end_blk   = b_iter + step_blks;

        for (int64_t blk = b_iter + wave; blk < end_blk; blk += 4) {
            const int32_t phys_blk = bt_row[blk];
            if (phys_blk < 0) continue;
            const int64_t g0   = blk * kQsaGroupsPerKvBlock;
            const uint4* k_blk = k_comp_u4 + int64_t(phys_blk) * (kQsaGroupsPerKvBlock * 16);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int gi = p * 4 + ld_g0;
                stg.k_u4[wave][gi][ld_u4 ^ (gi & 15)] = k_blk[gi * 16 + ld_u4];
            }
            asm volatile("" ::: "memory");

            Float4 acc = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint2 kw = stg.k_u2[wave][n_col][(ks * 4 + k_grp) ^ ((n_col & 15) << 1)];
                acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                    a_reg[ks], __builtin_bit_cast(Bf16x4, kw), acc, 0, 0, 0);
            }

            float sc = kNegInf; int32_t g32 = -1; bool beat = false;
            const int64_t g = g0 + n_col;
            if (k_grp == 0 && g < nc) {
                sc   = (fmaxf(0.f, acc[0]) + fmaxf(0.f, acc[1]) + fmaxf(0.f, acc[2]) + fmaxf(0.f, acc[3])) * kInvSqrt128;
                g32  = int32_t(g);
                beat = score_gt(sc, g32, min_val, min_idx);
            }
            const uint32_t bm = uint32_t(__ballot(beat) & 0xFFFFULL);
            if (bm) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&s_m[0], __popc(bm));
                base = __shfl(base, 0, 64);
                if (beat) {
                    const int slot = base + __popc(bm & ((1u << n_col) - 1u));
                    s_buf_v[512 + slot] = sc;
                    s_buf_i[512 + slot] = g32;
                }
            }
        }

        b_iter = end_blk;
        __syncthreads();
        cur_cnt = s_m[0];
        __syncthreads();
        if (cur_cnt >= 256 || (b_iter >= nblks && cur_cnt > 0)) {
            for (int i = tid; i < 512; i += 256) { s_buf_v[i] = s_top_v[i]; s_buf_i[i] = s_top_i[i]; }
            __syncthreads();
            lds_radix_select_top512_fast(s_buf_v, s_buf_i, 512 + cur_cnt, s_top_v, s_top_i,
                                         stg.rad.hist, stg.rad.cut_v, stg.rad.cut_i, s_m, s_wsum, tid);
            min_val = s_top_v[511];
            min_idx = s_top_i[511];
            if (tid == 0) s_m[0] = 0;
            cur_cnt = 0;
            __syncthreads();
        }
    }

    bitonic_sort_512_desc_fast(s_top_v, s_top_i, tid);
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int c    = tid + pass * 256;
        const int g    = s_top_i[c];
        const int base = (g >= 0) ? (g * 4) : -1;
        out_row[c * 4 + 0] = (g >= 0) ? (base + 0) : -1;
        out_row[c * 4 + 1] = (g >= 0) ? (base + 1) : -1;
        out_row[c * 4 + 2] = (g >= 0) ? (base + 2) : -1;
        out_row[c * 4 + 3] = (g >= 0) ? (base + 3) : -1;
    }
    if (tid < 3) {
        const int64_t tail_pos = nc * 4 + tid;
        out_row[2048 + tid] = (tail_pos <= pos) ? int32_t(tail_pos) : -1;
    }
}

// ============================================================================
// 3C. QSA Prefill Helpers: prepare_q_norm, gather_k_tile, TURBO V2 reduce_merge_topk512
// ============================================================================

__global__ __launch_bounds__(64, 8)
void qsa_prepare_q_norm_bf16_kernel(
    const uint16_t* __restrict__ qk_idx_bf16,
    const uint16_t* __restrict__ q_norm_w,
    const float*    __restrict__ cos_sin,
    const int64_t*  __restrict__ positions,
    const int64_t*  __restrict__ mrope_pos_3d,
    const int64_t*  __restrict__ rope_delta_dev,
    uint16_t*       __restrict__ q_idx_norm_bf16
) {
    const int tok  = blockIdx.x;
    const int h    = blockIdx.y;
    const int lane = threadIdx.x;
    const int d0   = lane;
    const int d1   = lane + 64;

    const uint16_t* q_src = qk_idx_bf16 + int64_t(tok) * 640 + h * 128;
    const float x0 = bf16_to_f32(q_src[d0]);
    const float x1 = bf16_to_f32(q_src[d1]);

    const float sq      = wave64_sum_dpp(x0 * x0 + x1 * x1);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + kRmsNormEps);

    const uint16_t b0 = f32_to_bf16_rne(x0 * inv_rms * (1.0f + bf16_to_f32(q_norm_w[d0])));
    const uint16_t b1 = f32_to_bf16_rne(x1 * inv_rms * (1.0f + bf16_to_f32(q_norm_w[d1])));

    const float rot0 = apply_qsa_q_rope64_wave64(
        bf16_to_f32(b0), cos_sin, positions, mrope_pos_3d, rope_delta_dev, tok, lane);

    uint16_t* dst = q_idx_norm_bf16 + (int64_t(tok) * 4 + h) * 128;
    dst[d0] = f32_to_bf16_rne(rot0);
    dst[d1] = b1;
}

__global__ __launch_bounds__(64, 8)
void qsa_gather_k_tile_bf16_kernel(
    const uint4*   __restrict__ k_comp_paged_u4,
    const int32_t* __restrict__ block_table,
    int32_t                     bt_stride,
    int32_t                     req_slot,
    int32_t                     g_start,
    int32_t                     g_count,
    uint4*         __restrict__ k_tile_u4
) {
    const int local_g = blockIdx.x * 4 + (threadIdx.x >> 4);
    if (local_g >= g_count) return;

    const int vec_idx      = threadIdx.x & 15;
    const int64_t g        = int64_t(g_start) + local_g;
    const int64_t blk_idx  = g / kQsaGroupsPerKvBlock;
    const int64_t g_in_blk = g & (kQsaGroupsPerKvBlock - 1);

    int32_t phys_blk = -1;
    if (g >= 0 && blk_idx >= 0 && blk_idx < bt_stride) {
        phys_blk = block_table[int64_t(req_slot) * bt_stride + blk_idx];
    }

    uint4* dst = k_tile_u4 + int64_t(local_g) * 16;
    if (phys_blk >= 0) {
        const uint4* src = k_comp_paged_u4 +
            (int64_t(phys_blk) * kQsaGroupsPerKvBlock + g_in_blk) * 16;
        dst[vec_idx] = src[vec_idx];
    } else {
        dst[vec_idx] = make_uint4(0u, 0u, 0u, 0u);
    }
}

__global__ __launch_bounds__(256, 4)
void qsa_reduce_merge_topk512_turbo_kernel(
    const float*   __restrict__ scores_4h_f32,
    const int64_t* __restrict__ positions,
    int32_t                     g_start,
    int32_t                     g_count,
    int32_t                     is_first_tile,
    int32_t                     finalize_to_out,
    float*         __restrict__ run_top_val,
    int32_t*       __restrict__ run_top_idx,
    int32_t*       __restrict__ out_topk_indices
) {
    const int t    = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const int64_t pos = positions[t];
    int64_t num_complete = (pos >= 0) ? ((pos + 1) / 4) : 0;

    if (num_complete <= 512) {
        if (finalize_to_out != 0 && out_topk_indices != nullptr) {
            int32_t* out_row = out_topk_indices + int64_t(t) * 2051;
            const int valid_toks = int(num_complete * 4);
            for (int i = tid; i < 2048; i += 256) out_row[i] = (i < valid_toks) ? i : -1;
            if (tid < 3) {
                const int64_t tail_pos = num_complete * 4 + tid;
                out_row[2048 + tid] = (tail_pos <= pos) ? int32_t(tail_pos) : -1;
            }
        }
        return;
    }

    int64_t valid_end = num_complete - int64_t(g_start);
    if (valid_end > g_count) valid_end = g_count;
    if (valid_end < 0) valid_end = 0;

    if (valid_end == 0 && is_first_tile == 0 && finalize_to_out == 0) return;

    constexpr float kNegInf     = -__builtin_inff();
    constexpr float kInvSqrt128 = 0.08838834764831845f;

    // 12,352 B total LDS (12.1 KiB -> 4 CTAs/CU = 16 waves/CU MAX occupancy!)
    // Keeps s_val[0..511] ALWAYS sorted descending -> 0 extra sort on finalize, 6-barrier Batcher half-merge on mid/fin!
    __shared__ float   s_val[1024];  // 4,096 B ([0..511] running top-512, [512..1023] cut/cand buffer!)
    __shared__ int32_t s_idx[1024];  // 4,096 B
    __shared__ int32_t s_hist[1024]; // 4,096 B (used on is_first_tile==1 10-bit fine radix!)
    __shared__ int32_t s_meta[8];
    __shared__ int32_t s_wsum[4];

    const float* s0 = scores_4h_f32 + (int64_t(t) * 4 + 0) * g_count;
    const float* s1 = s0 + g_count;
    const float* s2 = s1 + g_count;
    const float* s3 = s2 + g_count;

    float*   run_v = run_top_val + int64_t(t) * 512;
    int32_t* run_i = run_top_idx + int64_t(t) * 512;

    const bool aligned4 = ((g_count & 3) == 0);
    const float4* s0_4  = reinterpret_cast<const float4*>(s0);
    const float4* s1_4  = reinterpret_cast<const float4*>(s1);
    const float4* s2_4  = reinterpret_cast<const float4*>(s2);
    const float4* s3_4  = reinterpret_cast<const float4*>(s3);

    const int32_t ve32 = int32_t(valid_end);
    int32_t c_base = 0;

    if (is_first_tile != 0) {
        if (ve32 <= 512) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int g = tid + p * 256;
                if (g < ve32) {
                    s_val[g] = (fmaxf(0.f, s0[g]) + fmaxf(0.f, s1[g]) +
                                fmaxf(0.f, s2[g]) + fmaxf(0.f, s3[g])) * kInvSqrt128;
                    s_idx[g] = g_start + g;
                } else {
                    s_val[g] = kNegInf;
                    s_idx[g] = -1;
                }
            }
            __syncthreads();
            bitonic_sort_512_desc_fast(s_val, s_idx, tid);
            c_base = ve32;
        } else {
            // 10-bit fine (32 bins/octave!) L2-streaming Top-512 select (ZERO 16 KiB s_in buffer!)
            s_hist[tid]       = 0;
            s_hist[tid + 256] = 0;
            s_hist[tid + 512] = 0;
            s_hist[tid + 768] = 0;
            if (tid == 0) { s_meta[0] = 0; s_meta[3] = 0; s_meta[4] = 0; }
            __syncthreads();

            if (aligned4) {
                const int32_t v4 = ve32 >> 2;
                for (int32_t vi = tid; vi < v4; vi += 256) {
                    const float4 a = s0_4[vi], b = s1_4[vi], c = s2_4[vi], d = s3_4[vi];
                    atomicAdd(&s_hist[bin10_fine(f32_to_desc_key((fmaxf(0.f, a.x) + fmaxf(0.f, b.x) + fmaxf(0.f, c.x) + fmaxf(0.f, d.x)) * kInvSqrt128))], 1);
                    atomicAdd(&s_hist[bin10_fine(f32_to_desc_key((fmaxf(0.f, a.y) + fmaxf(0.f, b.y) + fmaxf(0.f, c.y) + fmaxf(0.f, d.y)) * kInvSqrt128))], 1);
                    atomicAdd(&s_hist[bin10_fine(f32_to_desc_key((fmaxf(0.f, a.z) + fmaxf(0.f, b.z) + fmaxf(0.f, c.z) + fmaxf(0.f, d.z)) * kInvSqrt128))], 1);
                    atomicAdd(&s_hist[bin10_fine(f32_to_desc_key((fmaxf(0.f, a.w) + fmaxf(0.f, b.w) + fmaxf(0.f, c.w) + fmaxf(0.f, d.w)) * kInvSqrt128))], 1);
                }
                for (int32_t g = (v4 << 2) + tid; g < ve32; g += 256) {
                    const float sc = (fmaxf(0.f, s0[g]) + fmaxf(0.f, s1[g]) + fmaxf(0.f, s2[g]) + fmaxf(0.f, s3[g])) * kInvSqrt128;
                    atomicAdd(&s_hist[bin10_fine(f32_to_desc_key(sc))], 1);
                }
            } else {
                for (int32_t g = tid; g < ve32; g += 256) {
                    const float sc = (fmaxf(0.f, s0[g]) + fmaxf(0.f, s1[g]) + fmaxf(0.f, s2[g]) + fmaxf(0.f, s3[g])) * kInvSqrt128;
                    atomicAdd(&s_hist[bin10_fine(f32_to_desc_key(sc))], 1);
                }
            }
            __syncthreads();

            const int32_t b0 = s_hist[4 * tid + 0], b1 = s_hist[4 * tid + 1];
            const int32_t b2 = s_hist[4 * tid + 2], b3 = s_hist[4 * tid + 3];
            const int32_t s4 = b0 + b1 + b2 + b3;
            int32_t inc = s4;
            #pragma unroll
            for (int d = 1; d < 64; d <<= 1) {
                int32_t x = __shfl_up(inc, d, 64);
                if (lane >= d) inc += x;
            }
            if (lane == 63) s_wsum[wave] = inc;
            if (tid == 0) { s_meta[1] = 1024; s_meta[2] = 0; }
            __syncthreads();

            int32_t bw = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) if (w < wave) bw += s_wsum[w];
            const int32_t excl = bw + inc - s4;
            const int32_t incl = bw + inc;
            if (excl < 512 && incl >= 512) {
                if      (excl + b0 >= 512)           { s_meta[1] = 4 * tid + 0; s_meta[2] = excl; }
                else if (excl + b0 + b1 >= 512)      { s_meta[1] = 4 * tid + 1; s_meta[2] = excl + b0; }
                else if (excl + b0 + b1 + b2 >= 512) { s_meta[1] = 4 * tid + 2; s_meta[2] = excl + b0 + b1; }
                else                                 { s_meta[1] = 4 * tid + 3; s_meta[2] = excl + b0 + b1 + b2; }
            }
            __syncthreads();

            const uint32_t cbin0 = uint32_t(s_meta[1]);
            const int32_t  ab0   = s_meta[2];

            auto emit_p0 = [&](bool ok, float sc, int32_t gi) {
                bool is_ab = false, is_cu = false;
                if (ok) {
                    const uint32_t b = bin10_fine(f32_to_desc_key(sc));
                    is_ab = (b < cbin0);
                    is_cu = (b == cbin0);
                }
                const uint64_t am = __ballot(is_ab);
                if (am) {
                    int base = 0;
                    if (lane == 0) base = atomicAdd(&s_meta[0], __popcll(am));
                    base = __shfl(base, 0, 64);
                    if (is_ab) {
                        const int slot = base + __popcll(am & ((1ULL << lane) - 1ULL));
                        s_val[slot] = sc; s_idx[slot] = gi;
                    }
                }
                const uint64_t cm = __ballot(is_cu);
                if (cm) {
                    const int ccnt = __popcll(cm);
                    int base = 0;
                    if (lane == 0) base = atomicAdd(&s_meta[3], ccnt);
                    base = __shfl(base, 0, 64);
                    if (base + ccnt <= 512) {
                        if (is_cu) {
                            const int slot = base + __popcll(cm & ((1ULL << lane) - 1ULL));
                            s_val[512 + slot] = sc; s_idx[512 + slot] = gi;
                        }
                    } else if (lane == 0) {
                        s_meta[4] = 1;
                    }
                }
            };

            if (aligned4) {
                const int32_t v4 = ve32 >> 2;
                for (int32_t vb = 0; vb < v4; vb += 256) {
                    const int32_t vi = vb + tid;
                    const bool    ok = (vi < v4);
                    float4 a{}, b{}, c{}, d{};
                    if (ok) { a = s0_4[vi]; b = s1_4[vi]; c = s2_4[vi]; d = s3_4[vi]; }
                    const int32_t g0 = vi << 2;
                    emit_p0(ok, (fmaxf(0.f, a.x) + fmaxf(0.f, b.x) + fmaxf(0.f, c.x) + fmaxf(0.f, d.x)) * kInvSqrt128, g_start + g0 + 0);
                    emit_p0(ok, (fmaxf(0.f, a.y) + fmaxf(0.f, b.y) + fmaxf(0.f, c.y) + fmaxf(0.f, d.y)) * kInvSqrt128, g_start + g0 + 1);
                    emit_p0(ok, (fmaxf(0.f, a.z) + fmaxf(0.f, b.z) + fmaxf(0.f, c.z) + fmaxf(0.f, d.z)) * kInvSqrt128, g_start + g0 + 2);
                    emit_p0(ok, (fmaxf(0.f, a.w) + fmaxf(0.f, b.w) + fmaxf(0.f, c.w) + fmaxf(0.f, d.w)) * kInvSqrt128, g_start + g0 + 3);
                }
                const int32_t tail0 = v4 << 2;
                if (tail0 < ve32) {
                    const int32_t g = tail0 + tid;
                    const bool ok = (g < ve32);
                    const float sc = ok ? ((fmaxf(0.f, s0[g]) + fmaxf(0.f, s1[g]) + fmaxf(0.f, s2[g]) + fmaxf(0.f, s3[g])) * kInvSqrt128) : kNegInf;
                    emit_p0(ok, sc, g_start + g);
                }
            } else {
                for (int32_t gb = 0; gb < ve32; gb += 256) {
                    const int32_t g = gb + tid;
                    const bool ok = (g < ve32);
                    const float sc = ok ? ((fmaxf(0.f, s0[g]) + fmaxf(0.f, s1[g]) + fmaxf(0.f, s2[g]) + fmaxf(0.f, s3[g])) * kInvSqrt128) : kNegInf;
                    emit_p0(ok, sc, g_start + g);
                }
            }
            __syncthreads();

            const int32_t needed0 = 512 - ab0;
            const int32_t ccnt0   = s_meta[3];
            if (needed0 > 0) {
                if (s_meta[4] == 0 && ccnt0 <= 512) {
                    if (ccnt0 > needed0) {
                        for (int i = ccnt0 + tid; i < 512; i += 256) { s_val[512 + i] = kNegInf; s_idx[512 + i] = -1; }
                        __syncthreads();
                        if (ccnt0 <= 128) bitonic_sort_128_wave0<true>(s_val + 512, s_idx + 512, tid);
                        else              bitonic_sort_512_desc_fast(s_val + 512, s_idx + 512, tid);
                    }
                    for (int i = tid; i < needed0; i += 256) {
                        s_val[ab0 + i] = s_val[512 + i];
                        s_idx[ab0 + i] = s_idx[512 + i];
                    }
                    __syncthreads();
                } else {
                    // Rare adversarial cut-bin overflow (>512 ties in one bin): exact 4-pass radix + index tie-break!
                    uint32_t prefix = 0u, pmask = 0u;
                    int32_t  needed = needed0;
                    for (int pass = 0; pass < 4; ++pass) {
                        const int sh = 24 - pass * 8;
                        s_hist[tid] = 0;
                        __syncthreads();
                        for (int g = tid; g < ve32; g += 256) {
                            const float sc = (fmaxf(0.f, s0[g]) + fmaxf(0.f, s1[g]) + fmaxf(0.f, s2[g]) + fmaxf(0.f, s3[g])) * kInvSqrt128;
                            const uint32_t k = f32_to_desc_key(sc);
                            if (bin10_fine(k) == cbin0 && (k & pmask) == prefix) atomicAdd(&s_hist[(k >> sh) & 0xFFu], 1);
                        }
                        __syncthreads();
                        const int32_t cnt = s_hist[tid];
                        int32_t inc2 = cnt;
                        #pragma unroll
                        for (int d = 1; d < 64; d <<= 1) { int32_t x = __shfl_up(inc2, d, 64); if (lane >= d) inc2 += x; }
                        if (lane == 63) s_wsum[wave] = inc2;
                        __syncthreads();
                        int32_t bw2 = 0;
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) if (w < wave) bw2 += s_wsum[w];
                        if (bw2 + inc2 - cnt < needed && bw2 + inc2 >= needed) { s_meta[1] = tid; s_meta[2] = bw2 + inc2 - cnt; }
                        __syncthreads();
                        const uint32_t cb = uint32_t(s_meta[1]);
                        const int32_t ab2 = s_meta[2];
                        if (ab2 > 0) {
                            for (int gb = 0; gb < ve32; gb += 256) {
                                const int g = gb + tid;
                                float sc = kNegInf; bool hit = false;
                                if (g < ve32) {
                                    sc = (fmaxf(0.f, s0[g]) + fmaxf(0.f, s1[g]) + fmaxf(0.f, s2[g]) + fmaxf(0.f, s3[g])) * kInvSqrt128;
                                    const uint32_t k = f32_to_desc_key(sc);
                                    hit = (bin10_fine(k) == cbin0) && ((k & pmask) == prefix) && (((k >> sh) & 0xFFu) < cb);
                                }
                                const uint64_t m = __ballot(hit);
                                if (m) {
                                    int base = 0;
                                    if (lane == 0) base = atomicAdd(&s_meta[0], __popcll(m));
                                    base = __shfl(base, 0, 64);
                                    if (hit) {
                                        const int slot = base + __popcll(m & ((1ULL << lane) - 1ULL));
                                        if (slot < 512) { s_val[slot] = sc; s_idx[slot] = g_start + g; }
                                    }
                                }
                            }
                        }
                        __syncthreads();
                        prefix |= (cb << sh); pmask |= (0xFFu << sh); needed -= ab2;
                        if (needed <= 0) break;
                    }
                    if (needed > 0) {
                        // Since g_start + g increases strictly monotonically with g, the first `needed` exact ties are exact!
                        for (int gb = 0; gb < ve32 && s_meta[0] < 512; gb += 256) {
                            const int g = gb + tid;
                            float sc = kNegInf; bool hit = false;
                            if (g < ve32) {
                                sc = (fmaxf(0.f, s0[g]) + fmaxf(0.f, s1[g]) + fmaxf(0.f, s2[g]) + fmaxf(0.f, s3[g])) * kInvSqrt128;
                                hit = (f32_to_desc_key(sc) == prefix);
                            }
                            const uint64_t m = __ballot(hit);
                            if (m) {
                                int base = 0;
                                if (lane == 0) base = atomicAdd(&s_meta[0], __popcll(m));
                                base = __shfl(base, 0, 64);
                                if (hit) {
                                    const int slot = base + __popcll(m & ((1ULL << lane) - 1ULL));
                                    if (slot < 512) { s_val[slot] = sc; s_idx[slot] = g_start + g; }
                                }
                            }
                            __syncthreads();
                        }
                    }
                }
            }
            // Keep s_val[0..511] strictly sorted descending so subsequent mid/fin tiles use 6-barrier Batcher half-merge!
            bitonic_sort_512_desc_fast(s_val, s_idx, tid);
            c_base = ve32;
        }
    } else {
        reinterpret_cast<float2*>(s_val)[tid] = reinterpret_cast<const float2*>(run_v)[tid];
        reinterpret_cast<int2*>(s_idx)[tid]   = reinterpret_cast<const int2*>(run_i)[tid];
        if (tid == 0) s_meta[7] = 0;
        __syncthreads();

        float   min_v   = s_val[511];
        int32_t min_i   = s_idx[511];
        int32_t cur_cnt = 0;

        auto emit_cand = [&](bool ok, float sc, int32_t gi) {
            const bool beat = ok && score_gt(sc, gi, min_v, min_i);
            const uint64_t m = __ballot(beat);
            if (m) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&s_meta[7], __popcll(m));
                base = __shfl(base, 0, 64);
                if (beat) {
                    const int slot = base + __popcll(m & ((1ULL << lane) - 1ULL));
                    s_val[512 + slot] = sc;
                    s_idx[512 + slot] = gi;
                }
            }
        };

        while (c_base < ve32) {
            const int32_t room = 512 - cur_cnt;
            const int32_t rem  = ve32 - c_base;
            const int32_t clen = (room < rem) ? room : rem;
            const int32_t cend = c_base + clen;

            if (aligned4 && ((c_base & 3) == 0)) {
                const int32_t v4_b = c_base >> 2;
                const int32_t v4_e = cend >> 2;
                for (int32_t vb = v4_b; vb < v4_e; vb += 256) {
                    const int32_t vi = vb + tid;
                    const bool    ok = (vi < v4_e);
                    float4 a{}, b{}, c{}, d{};
                    if (ok) { a = s0_4[vi]; b = s1_4[vi]; c = s2_4[vi]; d = s3_4[vi]; }
                    const int32_t g0 = vi << 2;
                    emit_cand(ok, (fmaxf(0.f, a.x) + fmaxf(0.f, b.x) + fmaxf(0.f, c.x) + fmaxf(0.f, d.x)) * kInvSqrt128, g_start + g0 + 0);
                    emit_cand(ok, (fmaxf(0.f, a.y) + fmaxf(0.f, b.y) + fmaxf(0.f, c.y) + fmaxf(0.f, d.y)) * kInvSqrt128, g_start + g0 + 1);
                    emit_cand(ok, (fmaxf(0.f, a.z) + fmaxf(0.f, b.z) + fmaxf(0.f, c.z) + fmaxf(0.f, d.z)) * kInvSqrt128, g_start + g0 + 2);
                    emit_cand(ok, (fmaxf(0.f, a.w) + fmaxf(0.f, b.w) + fmaxf(0.f, c.w) + fmaxf(0.f, d.w)) * kInvSqrt128, g_start + g0 + 3);
                }
                const int32_t tail0 = v4_e << 2;
                if (tail0 < cend) {
                    const int32_t g = tail0 + tid;
                    const bool ok = (g < cend);
                    const float sc = ok ? ((fmaxf(0.f, s0[g]) + fmaxf(0.f, s1[g]) + fmaxf(0.f, s2[g]) + fmaxf(0.f, s3[g])) * kInvSqrt128) : kNegInf;
                    emit_cand(ok, sc, g_start + g);
                }
            } else {
                for (int32_t gb = c_base; gb < cend; gb += 256) {
                    const int32_t g = gb + tid;
                    const bool ok = (g < cend);
                    const float sc = ok ? ((fmaxf(0.f, s0[g]) + fmaxf(0.f, s1[g]) + fmaxf(0.f, s2[g]) + fmaxf(0.f, s3[g])) * kInvSqrt128) : kNegInf;
                    emit_cand(ok, sc, g_start + g);
                }
            }

            c_base = cend;
            __syncthreads();
            cur_cnt = s_meta[7];
            __syncthreads();
            if (cur_cnt >= 256 || (c_base >= ve32 && cur_cnt > 0)) {
                batcher_merge_sorted512_desc(s_val, s_idx, cur_cnt, tid);
                min_v = s_val[511];
                min_i = s_idx[511];
                if (tid == 0) s_meta[7] = 0;
                cur_cnt = 0;
                __syncthreads();
            }
        }
    }

    if (finalize_to_out != 0 && out_topk_indices != nullptr) {
        // s_val[0..511] is ALREADY strictly sorted descending -> 0 extra sort barriers!
        int32_t* out_row = out_topk_indices + int64_t(t) * 2051;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int c    = tid + pass * 256;
            const int g    = s_idx[c];
            const int base = (g >= 0) ? (g * 4) : -1;
            out_row[c * 4 + 0] = (g >= 0) ? (base + 0) : -1;
            out_row[c * 4 + 1] = (g >= 0) ? (base + 1) : -1;
            out_row[c * 4 + 2] = (g >= 0) ? (base + 2) : -1;
            out_row[c * 4 + 3] = (g >= 0) ? (base + 3) : -1;
        }
        if (tid < 3) {
            const int64_t tail_pos = num_complete * 4 + tid;
            out_row[2048 + tid] = (tail_pos <= pos) ? int32_t(tail_pos) : -1;
        }
    } else {
        reinterpret_cast<float2*>(run_v)[tid] = reinterpret_cast<const float2*>(s_val)[tid];
        reinterpret_cast<int2*>(run_i)[tid]   = reinterpret_cast<const int2*>(s_idx)[tid];
    }
}

// ============================================================================
// 4. TURBO V3 Prefill Paged GQA:
//    - Sparse & general prefill: ZERO-BARRIER Independent Wave64 MFMA (blockDim=64,
//      EXACT 8,192 B LDS -> up to 8 independent waves/CU! Zero __syncthreads(),
//      100% coalesced 512B BF16 / 144B NVFP4 loads, K @ Q^T -> register-only softmax ->
//      ZERO LDS P-transpose -> P @ V with 0-bank-conflict v_t_u2[4][256]!)
//    - Dense GQA=8 prefill (T>=16): FA2 8-Token Tile MFMA (3.58x BF16 / 5.80x NVFP4!)
// ============================================================================

template <int GQA_RATIO, bool IS_SPARSE, bool KV_NVFP4>
__global__ __launch_bounds__(64, 2)
void attn_paged_gqa_prefill_wave64_mfma_kernel(
    const uint4*    __restrict__ q_u4,
    const uint16_t* __restrict__ gate_u16,
    const void*     __restrict__ k_cache_ptr,
    const void*     __restrict__ v_cache_ptr,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const int32_t*  __restrict__ token_to_req_slot,
    const int64_t*  __restrict__ positions,
    const int32_t*  __restrict__ qsa_topk_indices,
    int32_t                      qsa_num_indices,
    uint16_t*       __restrict__ out_u16,
    int32_t                      q_heads_local,
    int32_t                      kv_heads_local
) {
    static_assert(GQA_RATIO >= 1 && GQA_RATIO <= 8, "GQA_RATIO in [1,8]");
    constexpr int   kTileKv = 16;
    constexpr float kNegInf = -__builtin_inff();

    const int tok   = int(blockIdx.x);
    const int hkv   = int(blockIdx.y);
    const int lane  = int(threadIdx.x);
    const int n_col = lane & 15;   // 0..15
    const int k_grp = lane >> 4;   // 0..3
    const int sg    = lane >> 5;   // 0..1 (2 sub-groups of 32 threads)
    const int sl    = lane & 31;   // 0..31

    const int req_slot       = token_to_req_slot[tok];
    const int64_t max_pos    = positions[tok];
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    const int64_t dense_len  = (max_pos >= 0) ? ((max_pos < max_pos_bt) ? (max_pos + 1) : max_pos_bt) : 0;
    const int32_t* bt_row    = (req_slot >= 0) ? (block_table + int64_t(req_slot) * bt_stride) : nullptr;
    const int64_t total_len  = (req_slot >= 0) ? (IS_SPARSE ? int64_t(qsa_num_indices) : dense_len) : 0;
    const int32_t* topk_row  = IS_SPARSE ? (qsa_topk_indices + int64_t(tok) * qsa_num_indices) : nullptr;

    // EXACT 8,192 B LDS -> up to 8 independent zero-barrier Wave64s per CU!
    union WaveKvLds {
        uint4 k_u4[16][32];        // 8,192 B (XOR-swizzled by kv & 15)
        uint2 k_u2[16][64];        // 8,192 B
        uint2 v_t_u2[4][256];      // 8,192 B (0-bank-conflict swiz_d = d ^ (d >> 4)!)
    };
    alignas(16) __shared__ WaveKvLds s_kv;

    // Prologue: load Q[0..GQA_RATIO-1, 0..255] via coalesced 512B bursts into s_kv -> q_reg[16]
    for (int h = sg; h < GQA_RATIO; h += 2) {
        const int hq = hkv * GQA_RATIO + h;
        s_kv.k_u4[h][sl] = q_u4[(int64_t(tok) * q_heads_local + hq) * 32 + sl];
    }
    asm volatile("" ::: "memory");

    Bf16x4 q_bf[16];
    [[maybe_unused]] Fp16x4 q_fp[16];
    float  q_scale = kAttnScaleLog2E;

    #pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
        const uint2 qu = (n_col < GQA_RATIO) ? s_kv.k_u2[n_col][ks * 4 + k_grp] : make_uint2(0u, 0u);
        q_bf[ks] = __builtin_bit_cast(Bf16x4, qu);
    }

    if constexpr (KV_NVFP4) {
        float amax = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint2 qu = __builtin_bit_cast(uint2, q_bf[ks]);
            amax = fmaxf(amax, fmaxf(fabsf(bf16_lo_to_f32(qu.x)), fabsf(bf16_hi_to_f32(qu.x))));
            amax = fmaxf(amax, fmaxf(fabsf(bf16_lo_to_f32(qu.y)), fabsf(bf16_hi_to_f32(qu.y))));
        }
        amax = fmaxf(amax, __shfl_xor(amax, 16, 64));
        amax = fmaxf(amax, __shfl_xor(amax, 32, 64));
        const float qs  = (amax > 0.0f && isfinite(amax)) ? ceil_pow2_ue8m0(amax) : 1.0f;
        const float inv = 1.0f / qs;
        q_scale = qs * kAttnScaleLog2E;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint2 qu   = __builtin_bit_cast(uint2, q_bf[ks]);
            const Fp16x2 h01 = __builtin_amdgcn_cvt_pkrtz(bf16_lo_to_f32(qu.x) * inv, bf16_hi_to_f32(qu.x) * inv);
            const Fp16x2 h23 = __builtin_amdgcn_cvt_pkrtz(bf16_lo_to_f32(qu.y) * inv, bf16_hi_to_f32(qu.y) * inv);
            q_fp[ks] = Fp16x4{h01[0], h01[1], h23[0], h23[1]};
        }
    }
    asm volatile("" ::: "memory");

    Float4 o_acc[16];
    #pragma unroll
    for (int dn = 0; dn < 16; ++dn) o_acc[dn] = {0.f, 0.f, 0.f, 0.f};

    float m_cur = kNegInf;
    float l_cur = 0.0f;

    [[maybe_unused]] const uint4*   k_u4 = static_cast<const uint4*>(k_cache_ptr);
    [[maybe_unused]] const uint4*   v_u4 = static_cast<const uint4*>(v_cache_ptr);
    [[maybe_unused]] const uint8_t* k_u8 = static_cast<const uint8_t*>(k_cache_ptr);
    [[maybe_unused]] const uint8_t* v_u8 = static_cast<const uint8_t*>(v_cache_ptr);

    // Resolve next non-empty 16-key tile & detect QSA 4-token contiguous group fastpath (all_grp4)!
    auto resolve_next_tile = [&](int64_t& next_tb, uint32_t& out_vmask,
                                 int64_t& out_boff, bool& out_all_grp4) -> bool {
        while (next_tb < total_len) {
            const int64_t tb = next_tb;
            next_tb += kTileKv;
            int64_t my_ptok = -1;
            if (lane < kTileKv) {
                const int64_t idx = tb + lane;
                if (idx < total_len) {
                    const int64_t pos_kv = IS_SPARSE ? int64_t(topk_row[idx]) : idx;
                    if (pos_kv >= 0 && pos_kv <= max_pos) {
                        const int64_t lblk = pos_kv >> 6;
                        if (lblk < bt_stride) {
                            const int32_t pblk = bt_row[lblk];
                            if (pblk >= 0) {
                                my_ptok = ((int64_t(pblk) * kv_heads_local + hkv) * kKvBlockSize) + (pos_kv & 63);
                            }
                        }
                    }
                }
            }
            const uint32_t vm = uint32_t(__ballot(my_ptok >= 0) & 0xFFFFULL);
            if (vm == 0u) continue;

            bool grp4 = false;
            if (vm == 0xFFFFu) {
                const int pt_lo = int(uint32_t(uint64_t(my_ptok)));
                const int pt_hi = int(uint32_t(uint64_t(my_ptok) >> 32));
                const int g_lane = lane & ~3;
                const int64_t g0_pt = int64_t(
                    uint64_t(uint32_t(__shfl(pt_lo, g_lane, 64))) |
                    (uint64_t(uint32_t(__shfl(pt_hi, g_lane, 64))) << 32));
                const bool ok4 = (lane < kTileKv) && (my_ptok == g0_pt + (lane & 3));
                grp4 = ((__ballot(ok4) & 0xFFFFULL) == 0xFFFFULL);
            }
            out_vmask    = vm;
            out_boff     = KV_NVFP4 ? ((my_ptok >= 0) ? (my_ptok * kKvNvfp4TokBytes) : -1LL) : my_ptok;
            out_all_grp4 = grp4;
            return true;
        }
        out_vmask    = 0u;
        out_boff     = -1LL;
        out_all_grp4 = false;
        return false;
    };

    // Unified K/V loader (sg=0 owns groups 0 & 2 -> keys 0..3, 8..11; sg=1 owns groups 1 & 3 -> keys 4..7, 12..15).
    // On all_grp4 (99.2% of QSA sparse tiles!): 4 full-EXEC VGPR shuffles (0 divergent readlane/SGPR-saddr UB, 0 64-bit muls, 0 branches)!
    [[maybe_unused]] auto issue_nvfp4_8 = [&](const uint8_t* base_ptr, int64_t my_boff, bool all_grp4,
                             uint32_t w_out[8], uint8_t s_out[8]) {
        const int bo_lo = int(uint32_t(uint64_t(my_boff)));
        const int bo_hi = int(uint32_t(uint64_t(my_boff) >> 32));
        const int d_off = sl * 4;
        const int s_off = 128 + (sl >> 1);
        if (all_grp4) {
            const int kl0 = sg * 4;
            const int kl1 = (2 + sg) * 4;
            const int64_t g0_b = int64_t(uint64_t(uint32_t(__shfl(bo_lo, kl0, 64))) |
                                         (uint64_t(uint32_t(__shfl(bo_hi, kl0, 64))) << 32));
            const int64_t g1_b = int64_t(uint64_t(uint32_t(__shfl(bo_lo, kl1, 64))) |
                                         (uint64_t(uint32_t(__shfl(bo_hi, kl1, 64))) << 32));
            const uint8_t* p0 = base_ptr + g0_b;
            const uint8_t* p1 = base_ptr + g1_b;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint8_t* q0 = p0 + u * kKvNvfp4TokBytes;
                w_out[u]     = *reinterpret_cast<const uint32_t*>(q0 + d_off);
                s_out[u]     = q0[s_off];
                const uint8_t* q1 = p1 + u * kKvNvfp4TokBytes;
                w_out[4 + u] = *reinterpret_cast<const uint32_t*>(q1 + d_off);
                s_out[4 + u] = q1[s_off];
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int g_base = (p * 2 + sg) * 4;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int kl = g_base + u;
                    const int64_t bo = int64_t(uint64_t(uint32_t(__shfl(bo_lo, kl, 64))) |
                                               (uint64_t(uint32_t(__shfl(bo_hi, kl, 64))) << 32));
                    if (bo >= 0) {
                        const uint8_t* ptr = base_ptr + bo;
                        w_out[p * 4 + u] = *reinterpret_cast<const uint32_t*>(ptr + d_off);
                        s_out[p * 4 + u] = ptr[s_off];
                    } else {
                        w_out[p * 4 + u] = 0u;
                        s_out[p * 4 + u] = 0u;
                    }
                }
            }
        }
    };

    [[maybe_unused]] auto issue_bf16_8 = [&](const uint4* base_u4, int64_t my_ptok, bool all_grp4, uint4 b_out[8]) {
        const int pt_lo = int(uint32_t(uint64_t(my_ptok)));
        const int pt_hi = int(uint32_t(uint64_t(my_ptok) >> 32));
        if (all_grp4) {
            const int kl0 = sg * 4;
            const int kl1 = (2 + sg) * 4;
            const int64_t g0_pt = int64_t(uint64_t(uint32_t(__shfl(pt_lo, kl0, 64))) |
                                          (uint64_t(uint32_t(__shfl(pt_hi, kl0, 64))) << 32));
            const int64_t g1_pt = int64_t(uint64_t(uint32_t(__shfl(pt_lo, kl1, 64))) |
                                          (uint64_t(uint32_t(__shfl(pt_hi, kl1, 64))) << 32));
            const uint4* p0 = base_u4 + g0_pt * 32 + sl;
            const uint4* p1 = base_u4 + g1_pt * 32 + sl;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                b_out[u]     = p0[u * 32];
                b_out[4 + u] = p1[u * 32];
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int g_base = (p * 2 + sg) * 4;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int kl = g_base + u;
                    const int64_t pt = int64_t(uint64_t(uint32_t(__shfl(pt_lo, kl, 64))) |
                                               (uint64_t(uint32_t(__shfl(pt_hi, kl, 64))) << 32));
                    b_out[p * 4 + u] = (pt >= 0) ? base_u4[pt * 32 + sl] : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    };

    [[maybe_unused]] auto unpack_nvfp4_u4 = [](uint32_t w, uint8_t s) -> uint4 {
        Fp16x2 h0, h1, h2, h3;
        nvfp4_unpack8_to_fp16x2(w, fp8_pos_scale_to_fp16x2(s), h0, h1, h2, h3);
        return make_uint4(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                          __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3));
    };

    auto store_v_batch = [&](int sg4, uint4 a0, uint4 a1, uint4 a2, uint4 a3) {
        auto sp = [&](int d_even, uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3) {
            s_kv.v_t_u2[sg4][d_even ^ (d_even >> 4)]             = make_uint2(__builtin_amdgcn_perm(x1, x0, 0x05040100u),
                                                                              __builtin_amdgcn_perm(x3, x2, 0x05040100u));
            s_kv.v_t_u2[sg4][(d_even + 1) ^ ((d_even + 1) >> 4)] = make_uint2(__builtin_amdgcn_perm(x1, x0, 0x07060302u),
                                                                              __builtin_amdgcn_perm(x3, x2, 0x07060302u));
        };
        const int d0 = sl * 8;
        sp(d0 + 0, a0.x, a1.x, a2.x, a3.x);
        sp(d0 + 2, a0.y, a1.y, a2.y, a3.y);
        sp(d0 + 4, a0.z, a1.z, a2.z, a3.z);
        sp(d0 + 6, a0.w, a1.w, a2.w, a3.w);
    };

    int64_t  next_tb  = 0;
    uint32_t cur_vm   = 0u;
    int64_t  cur_boff = -1LL;
    bool     cur_grp4 = false;

    [[maybe_unused]] uint32_t k_w[8]{};
    [[maybe_unused]] uint8_t  k_s[8]{};
    [[maybe_unused]] uint4    k_b[8]{};

    if (resolve_next_tile(next_tb, cur_vm, cur_boff, cur_grp4)) {
        if constexpr (KV_NVFP4) issue_nvfp4_8(k_u8, cur_boff, cur_grp4, k_w, k_s);
        else                    issue_bf16_8(k_u4, cur_boff, cur_grp4, k_b);
    }

    while (cur_vm != 0u) {
        // ---- 1. Unpack prefetched K(cur) -> XOR-swizzled s_kv.k_u4 ----
        // Guard against AMD clang 24.0.0git (ROCm 10.1) AMDGPU live-range bug where
        // loop-carried VGPR arrays (k_w[0..7]) get clobbered as scratch temps inside
        // nvfp4_unpack8_to_fp16x2 right after loop-header rotation.
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int g_base = (p * 2 + sg) * 4;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int kv = g_base + u;
                if constexpr (KV_NVFP4) {
                    uint32_t kw_i = k_w[p * 4 + u];
                    uint32_t ks_i = k_s[p * 4 + u];
                    asm volatile("" : "+v"(kw_i), "+v"(ks_i));
                    s_kv.k_u4[kv][sl ^ (kv & 15)] = unpack_nvfp4_u4(kw_i, static_cast<uint8_t>(ks_i));
                } else {
                    s_kv.k_u4[kv][sl ^ (kv & 15)] = k_b[p * 4 + u];
                }
            }
        }

        // ---- 2a. PRE-ISSUE ALL 8 V(cur) loads right BEFORE K @ Q^T (100% overlapped with 256+ cycles!) ----
        // Keep separate v_w/v_s ONLY for KV_NVFP4 (guards clang 24 loop-carried PHI bug);
        // for BF16 reuse k_b[8] so gfx942/gfx950 keep 0 B scratch spills!
        [[maybe_unused]] uint32_t v_w[8]{};
        [[maybe_unused]] uint8_t  v_s[8]{};
        if constexpr (KV_NVFP4) issue_nvfp4_8(v_u8, cur_boff, cur_grp4, v_w, v_s);
        else                    issue_bf16_8(v_u4, cur_boff, cur_grp4, k_b);
        asm volatile("" ::: "memory");

        // ---- 2b. K @ Q^T (16x16x32 on gfx950, 16x16x16 on gfx90a/942; 0 bank conflicts!) ----
        Float4 qk = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int ks = 0; ks < 16; ks += 2) {
            const uint2 ku0 = s_kv.k_u2[n_col][((ks + 0) * 4 + k_grp) ^ (n_col << 1)];
            const uint2 ku1 = s_kv.k_u2[n_col][((ks + 1) * 4 + k_grp) ^ (n_col << 1)];
            if constexpr (KV_NVFP4) {
                qk = mfma_f16_k32_pair(__builtin_bit_cast(Fp16x4, ku0), __builtin_bit_cast(Fp16x4, ku1),
                                       q_fp[ks], q_fp[ks + 1], qk);
            } else {
                qk = mfma_bf16_k32_pair(__builtin_bit_cast(Bf16x4, ku0), __builtin_bit_cast(Bf16x4, ku1),
                                        q_bf[ks], q_bf[ks + 1], qk);
            }
        }
        asm volatile("" ::: "memory");

        // ---- 3a. Register-Only Online Softmax (Audit Q8 NaN Guard + >90% Rescale Skip!) ----
        float sc[4];
        bool  ok[4];
        float m_tile = kNegInf;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            sc[r] = qk[r] * q_scale;
            ok[r] = (n_col < GQA_RATIO) && (((cur_vm >> (k_grp * 4 + r)) & 1u) != 0u) && isfinite(sc[r]);
            if (!ok[r]) sc[r] = kNegInf;
            m_tile = fmaxf(m_tile, sc[r]);
        }
        m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 64));
        m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 32, 64));

        const float m_prev = m_cur;
        const float m_new  = isfinite(m_tile) ? fmaxf(m_prev, m_tile) : m_prev;
        const float alpha  = (m_prev == kNegInf || !isfinite(m_new)) ? 0.0f : hw_exp2(m_prev - m_new);

        float pv[4];
        float sum_p = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            pv[r] = (ok[r] && isfinite(m_new)) ? hw_exp2(sc[r] - m_new) : 0.0f;
            sum_p += pv[r];
        }
        sum_p += __shfl_xor(sum_p, 16, 64);
        sum_p += __shfl_xor(sum_p, 32, 64);
        l_cur = fmaf(l_cur, alpha, sum_p);
        m_cur = m_new;

        // Skip 192 AGPR-read/mul/write instructions on >90% of tiles where no active head increases m_cur!
        if (__ballot((n_col < GQA_RATIO) && (m_prev != kNegInf) && (alpha != 1.0f)) != 0ULL) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float ah = __shfl(alpha, k_grp * 4 + r, 64);
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) o_acc[dn][r] *= ah;
            }
        }

        [[maybe_unused]] Fp16x4 pf{};
        [[maybe_unused]] Bf16x4 pb{};
        if constexpr (KV_NVFP4) {
            const Fp16x2 a01 = __builtin_amdgcn_cvt_pkrtz(pv[0], pv[1]);
            const Fp16x2 a23 = __builtin_amdgcn_cvt_pkrtz(pv[2], pv[3]);
            pf = Fp16x4{a01[0], a01[1], a23[0], a23[1]};
        } else {
            const uint2 u0 = make_uint2(finite_f32x2_to_bf16x2_rne(pv[0], pv[1]),
                                        finite_f32x2_to_bf16x2_rne(pv[2], pv[3]));
            pb = __builtin_bit_cast(Bf16x4, u0);
        }

        // ---- 3b. Unpack already-arrived V(cur) -> s_kv.v_t_u2 (0 memory stall!) ----
        if constexpr (KV_NVFP4) {
            store_v_batch(sg,
                          unpack_nvfp4_u4(v_w[0], v_s[0]), unpack_nvfp4_u4(v_w[1], v_s[1]),
                          unpack_nvfp4_u4(v_w[2], v_s[2]), unpack_nvfp4_u4(v_w[3], v_s[3]));
            store_v_batch(2 + sg,
                          unpack_nvfp4_u4(v_w[4], v_s[4]), unpack_nvfp4_u4(v_w[5], v_s[5]),
                          unpack_nvfp4_u4(v_w[6], v_s[6]), unpack_nvfp4_u4(v_w[7], v_s[7]));
        } else {
            store_v_batch(sg,     k_b[0], k_b[1], k_b[2], k_b[3]);
            store_v_batch(2 + sg, k_b[4], k_b[5], k_b[6], k_b[7]);
        }

        // ---- 4a. Resolve & PRE-ISSUE NEXT tile's K loads BEFORE P @ V (100% overlapped with 256 cycles!) ----
        uint32_t nxt_vm   = 0u;
        int64_t  nxt_boff = -1LL;
        bool     nxt_grp4 = false;
        if (resolve_next_tile(next_tb, nxt_vm, nxt_boff, nxt_grp4)) {
            if constexpr (KV_NVFP4) issue_nvfp4_8(k_u8, nxt_boff, nxt_grp4, k_w, k_s);
            else                    issue_bf16_8(k_u4, nxt_boff, nxt_grp4, k_b);
        }
        asm volatile("" ::: "memory");

        // ---- 4b. P @ V (16 MFMAs, 0 bank conflicts, 0 barriers!) ----
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            const int   d  = dn * 16 + n_col;
            const uint2 vu = s_kv.v_t_u2[k_grp][d ^ (d >> 4)];
            if constexpr (KV_NVFP4) {
                o_acc[dn] = __builtin_amdgcn_mfma_f32_16x16x16f16(pf, __builtin_bit_cast(Fp16x4, vu), o_acc[dn], 0, 0, 0);
            } else {
                o_acc[dn] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(pb, __builtin_bit_cast(Bf16x4, vu), o_acc[dn], 0, 0, 0);
            }
        }
        asm volatile("" ::: "memory");

        cur_vm   = nxt_vm;
        cur_boff = nxt_boff;
        cur_grp4 = nxt_grp4;
    }

    // Epilogue (unconditional __shfl BEFORE head guard!)
    const float my_inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int   h     = k_grp * 4 + r;
        const float inv_l = __shfl(my_inv_l, h, 64);
        if (h < GQA_RATIO) {
            const int hq        = hkv * GQA_RATIO + h;
            const int64_t rbase = (int64_t(tok) * q_heads_local + hq) * 256 + n_col;
            #pragma unroll
            for (int dn = 0; dn < 16; ++dn) {
                const int64_t idx = rbase + dn * 16;
                const float g     = bf16_to_f32(gate_u16[idx]);
                out_u16[idx]      = f32_to_bf16_rne((o_acc[dn][r] * inv_l) * sigmoid_f32(g));
            }
        }
    }
}

template <int GQA_RATIO, bool KV_NVFP4>
__global__ __launch_bounds__(256, 2)
void attn_paged_gqa_prefill_dense_fa2_kernel(
    const uint4*    __restrict__ q_u4,
    const uint16_t* __restrict__ gate_u16,
    const void*     __restrict__ k_cache_ptr,
    const void*     __restrict__ v_cache_ptr,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const int32_t*  __restrict__ token_to_req_slot,
    const int64_t*  __restrict__ positions,
    uint16_t*       __restrict__ out_u16,
    int32_t                      num_tokens,
    int32_t                      q_heads_local,
    int32_t                      kv_heads_local
) {
    static_assert(GQA_RATIO == 2 || GQA_RATIO == 4 || GQA_RATIO == 8, "GQA_RATIO in {2,4,8}");
    constexpr int   kQT       = 64 / GQA_RATIO;
    constexpr int   kGqaShift = (GQA_RATIO == 8) ? 3 : ((GQA_RATIO == 4) ? 2 : 1);
    constexpr int   kGqaMask  = GQA_RATIO - 1;
    constexpr int   kTileKv   = 32;
    constexpr float kNegInf   = -__builtin_inff();

    const int tok0 = int(blockIdx.x) * kQT;
    const int hkv  = int(blockIdx.y);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int lcol = lane & 15;
    const int lgrp = lane >> 4;

    const int req0 = (tok0 < num_tokens) ? token_to_req_slot[tok0] : -1;
    bool all_same_req = (req0 >= 0);
    int64_t max_pos_cta = -1;
    int64_t min_pos_cta = INT64_MAX;

    #pragma unroll
    for (int t = 0; t < kQT; ++t) {
        const int tk = tok0 + t;
        if (tk < num_tokens) {
            const int r     = token_to_req_slot[tk];
            const int64_t p = positions[tk];
            if (r != req0 || r < 0) all_same_req = false;
            if (p > max_pos_cta) max_pos_cta = p;
            if (p < min_pos_cta) min_pos_cta = p;
        }
    }

    // Disjoint XOR-swizzled K (16 KiB) + V_t (16 KiB) = EXACT 32.0 KiB LDS (2 CTAs/CU = 2 waves/SIMD!)
    // Enables 2-barrier K/V software pipelining (down from 4 barriers) & 0 bank conflicts!
    struct alignas(16) Fa2PipelinedLds {
        union {
            uint4 k_u4[kTileKv][32]; // 16,384 B (swizzled: c8 ^ (u & 15))
            uint2 k_u2[kTileKv][64]; // 16,384 B (swizzled: c4 ^ ((u & 15) << 1))
            uint4 q_u4[64][16];      // 16,384 B (prologue Q half, swizzled: c8 ^ (qr & 15))
            uint2 q_u2[64][32];      // 16,384 B
        } k;
        uint2 v_t_u2[8][256];        // 16,384 B ([k4][d ^ (((d >> 4) & 3) << 2)])
    };
    __shared__ Fa2PipelinedLds lds;

    Bf16x4 q_bf[16];
    [[maybe_unused]] Fp16x4 q_fp[16];
    float  q_scale = kAttnScaleLog2E;

    const int my_q_row   = wave * 16 + lcol;
    const int my_tok     = tok0 + (my_q_row >> kGqaShift);
    const bool my_valid  = (my_tok < num_tokens) && (token_to_req_slot[my_tok] >= 0);
    const int64_t my_pos = my_valid ? positions[my_tok] : -1;

    const int q_ld_row = tid >> 4;
    const int q_ld_c8  = tid & 15;

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int qr = p * 16 + q_ld_row;
            const int tk = tok0 + (qr >> kGqaShift);
            const int hq = hkv * GQA_RATIO + (qr & kGqaMask);
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (tk < num_tokens) {
                qv = q_u4[(int64_t(tk) * q_heads_local + hq) * 32 + half * 16 + q_ld_c8];
            }
            lds.k.q_u4[qr][q_ld_c8 ^ (qr & 15)] = qv;
        }
        __syncthreads();
        const int qr_swz = (my_q_row & 15) << 1;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint2 qu = lds.k.q_u2[my_q_row][(ks * 4 + lgrp) ^ qr_swz];
            q_bf[half * 8 + ks] = __builtin_bit_cast(Bf16x4, qu);
        }
        __syncthreads();
    }

    if constexpr (KV_NVFP4) {
        float amax = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint2 qu = __builtin_bit_cast(uint2, q_bf[ks]);
            amax = fmaxf(amax, fmaxf(fabsf(bf16_lo_to_f32(qu.x)), fabsf(bf16_hi_to_f32(qu.x))));
            amax = fmaxf(amax, fmaxf(fabsf(bf16_lo_to_f32(qu.y)), fabsf(bf16_hi_to_f32(qu.y))));
        }
        amax = fmaxf(amax, __shfl_xor(amax, 16, 64));
        amax = fmaxf(amax, __shfl_xor(amax, 32, 64));
        const float qs  = (amax > 0.0f && isfinite(amax)) ? ceil_pow2_ue8m0(amax) : 1.0f;
        const float inv = 1.0f / qs;
        q_scale = qs * kAttnScaleLog2E;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint2 qu   = __builtin_bit_cast(uint2, q_bf[ks]);
            const Fp16x2 h01 = __builtin_amdgcn_cvt_pkrtz(bf16_lo_to_f32(qu.x) * inv, bf16_hi_to_f32(qu.x) * inv);
            const Fp16x2 h23 = __builtin_amdgcn_cvt_pkrtz(bf16_lo_to_f32(qu.y) * inv, bf16_hi_to_f32(qu.y) * inv);
            q_fp[ks] = Fp16x4{h01[0], h01[1], h23[0], h23[1]};
        }
    }

    Float4 o_acc[16];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) o_acc[nt] = {0.f, 0.f, 0.f, 0.f};

    float m_cur = kNegInf;
    float l_cur = 0.0f;

    [[maybe_unused]] const uint8_t* k_u8 = static_cast<const uint8_t*>(k_cache_ptr);
    [[maybe_unused]] const uint8_t* v_u8 = static_cast<const uint8_t*>(v_cache_ptr);
    [[maybe_unused]] const uint4*   k_u4 = static_cast<const uint4*>(k_cache_ptr);
    [[maybe_unused]] const uint4*   v_u4 = static_cast<const uint4*>(v_cache_ptr);

    [[maybe_unused]] const int ld_t_bf = tid >> 5;
    [[maybe_unused]] const int ld_c_bf = tid & 31;
    [[maybe_unused]] const int ld_t_nv = tid >> 4;
    [[maybe_unused]] const int ld_g_nv = tid & 15;

    // 4-lane DPP V-transpose thread geometry (256 threads = 8 k4-groups x 8 d-blocks x 4 k_in4 lanes)
    const int v_k4   = tid >> 5;        // 0..7 (key group of 4 consecutive keys)
    const int v_dblk = (lane >> 2) & 7; // 0..7 (8 dim blocks)
    const int v_kin4 = lane & 3;        // 0..3 (key within 4-key group)
    const int v_u    = v_k4 * 4 + v_kin4;

    auto swz_v_d = [](int d) -> int {
        return d ^ (((d >> 4) & 3) << 2);
    };

    auto load_k_tile = [&](int64_t ptok0, int32_t valid_u) {
        if constexpr (KV_NVFP4) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int u = p * 16 + ld_t_nv;
                Fp16x2 h0, h1, h2, h3, h4, h5, h6, h7;
                if (u < valid_u) {
                    const uint8_t* kt  = k_u8 + (ptok0 + u) * kKvNvfp4TokBytes;
                    const uint2 pack16 = reinterpret_cast<const uint2*>(kt)[ld_g_nv];
                    const Fp16x2 sc    = fp8_pos_scale_to_fp16x2(kt[128 + ld_g_nv]);
                    nvfp4_unpack8_to_fp16x2(pack16.x, sc, h0, h1, h2, h3);
                    nvfp4_unpack8_to_fp16x2(pack16.y, sc, h4, h5, h6, h7);
                } else {
                    h0 = h1 = h2 = h3 = h4 = h5 = h6 = h7 = Fp16x2{__fp16(0), __fp16(0)};
                }
                const int c8_0 = ld_g_nv * 2;
                lds.k.k_u4[u][c8_0       ^ (u & 15)] = make_uint4(
                    __builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                    __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3));
                lds.k.k_u4[u][(c8_0 + 1) ^ (u & 15)] = make_uint4(
                    __builtin_bit_cast(uint32_t, h4), __builtin_bit_cast(uint32_t, h5),
                    __builtin_bit_cast(uint32_t, h6), __builtin_bit_cast(uint32_t, h7));
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int u = p * 8 + ld_t_bf;
                lds.k.k_u4[u][ld_c_bf ^ (u & 15)] =
                    (u < valid_u) ? k_u4[(ptok0 + u) * 32 + ld_c_bf] : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto load_v_tile_swz = [&](int64_t ptok0, int32_t valid_u) {
        if constexpr (KV_NVFP4) {
            const uint8_t* vt = (v_u < valid_u) ? (v_u8 + (ptok0 + v_u) * kKvNvfp4TokBytes) : nullptr;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int g = p * 8 + v_dblk; // 0..15
                Fp16x2 h0, h1, h2, h3, h4, h5, h6, h7;
                if (vt != nullptr) {
                    const uint2 pack16 = reinterpret_cast<const uint2*>(vt)[g];
                    const Fp16x2 sc    = fp8_pos_scale_to_fp16x2(vt[128 + g]);
                    nvfp4_unpack8_to_fp16x2(pack16.x, sc, h0, h1, h2, h3);
                    nvfp4_unpack8_to_fp16x2(pack16.y, sc, h4, h5, h6, h7);
                } else {
                    h0 = h1 = h2 = h3 = h4 = h5 = h6 = h7 = Fp16x2{__fp16(0), __fp16(0)};
                }
                const uint2 u0 = transpose_4x4_u16_dpp(make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1)), v_kin4);
                const uint2 u1 = transpose_4x4_u16_dpp(make_uint2(__builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3)), v_kin4);
                const uint2 u2 = transpose_4x4_u16_dpp(make_uint2(__builtin_bit_cast(uint32_t, h4), __builtin_bit_cast(uint32_t, h5)), v_kin4);
                const uint2 u3 = transpose_4x4_u16_dpp(make_uint2(__builtin_bit_cast(uint32_t, h6), __builtin_bit_cast(uint32_t, h7)), v_kin4);
                const int d0 = g * 16 + v_kin4;
                lds.v_t_u2[v_k4][swz_v_d(d0 +  0)] = u0;
                lds.v_t_u2[v_k4][swz_v_d(d0 +  4)] = u1;
                lds.v_t_u2[v_k4][swz_v_d(d0 +  8)] = u2;
                lds.v_t_u2[v_k4][swz_v_d(d0 + 12)] = u3;
            }
        } else {
            const uint4* v_row = (v_u < valid_u) ? (v_u4 + (ptok0 + v_u) * 32) : nullptr;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint4 vv = (v_row != nullptr) ? v_row[p * 8 + v_dblk] : make_uint4(0u, 0u, 0u, 0u);
                const uint2 lo = transpose_4x4_u16_dpp(make_uint2(vv.x, vv.y), v_kin4);
                const uint2 hi = transpose_4x4_u16_dpp(make_uint2(vv.z, vv.w), v_kin4);
                const int d0   = p * 64 + v_dblk * 8 + v_kin4;
                lds.v_t_u2[v_k4][swz_v_d(d0 + 0)] = lo;
                lds.v_t_u2[v_k4][swz_v_d(d0 + 4)] = hi;
            }
        }
    };

    const int num_req_passes = all_same_req ? 1 : kQT;

    for (int rp = 0; rp < num_req_passes; ++rp) {
        int cur_req = req0;
        int64_t cur_max_pos = max_pos_cta;
        int64_t cur_min_pos = min_pos_cta;
        if (!all_same_req) {
            const int tk_rp = tok0 + rp;
            if (tk_rp >= num_tokens) continue;
            cur_req = token_to_req_slot[tk_rp];
            if (cur_req < 0) continue;
            bool seen = false;
            for (int prev = 0; prev < rp; ++prev) {
                if (token_to_req_slot[tok0 + prev] == cur_req) seen = true;
            }
            if (seen) continue;
            cur_max_pos = -1;
            cur_min_pos = INT64_MAX;
            for (int t = rp; t < kQT; ++t) {
                if (tok0 + t < num_tokens && token_to_req_slot[tok0 + t] == cur_req) {
                    const int64_t p = positions[tok0 + t];
                    if (p > cur_max_pos) cur_max_pos = p;
                    if (p < cur_min_pos) cur_min_pos = p;
                }
            }
        }
        if (cur_req < 0 || cur_max_pos < 0) continue;

        const bool my_req_active = my_valid && (token_to_req_slot[my_tok] == cur_req);
        const int32_t* bt_row    = block_table + int64_t(cur_req) * bt_stride;
        const int64_t  total_len = cur_max_pos + 1;

        auto next_valid_tile = [&](int64_t start_tb, int64_t& out_tb, int64_t& out_ptok0, int32_t& out_vu) -> bool {
            for (int64_t tb = start_tb; tb < total_len; tb += kTileKv) {
                const int64_t lblk = tb >> 6;
                const int32_t pblk = (lblk >= 0 && lblk < bt_stride) ? bt_row[lblk] : -1;
                if (pblk >= 0) {
                    out_tb    = tb;
                    out_ptok0 = ((int64_t(pblk) * kv_heads_local + hkv) * kKvBlockSize) + int32_t(tb & 63);
                    out_vu    = int32_t((total_len - tb < kTileKv) ? (total_len - tb) : kTileKv);
                    return true;
                }
            }
            return false;
        };

        int64_t cur_tb = 0, cur_ptok0 = 0;
        int32_t cur_vu = 0;
        if (!next_valid_tile(0, cur_tb, cur_ptok0, cur_vu)) continue;

        // Prologue: load first K tile into lds.k
        load_k_tile(cur_ptok0, cur_vu);
        __syncthreads();

        const int k_swz_col = (lcol & 15) << 1;

        // 2-Barrier K/V Software-Pipelined Main Loop!
        while (true) {
            int64_t nxt_tb = 0, nxt_ptok0 = 0;
            int32_t nxt_vu = 0;
            const bool has_nxt = next_valid_tile(cur_tb + kTileKv, nxt_tb, nxt_ptok0, nxt_vu);

            // Step 1: Q @ K(cur)^T (reads lds.k; 16x16x32 on gfx950, 16x16x16 on gfx90a/gfx942)
            Float4 qk0 = {0.f, 0.f, 0.f, 0.f};
            Float4 qk1 = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int ks = 0; ks < 16; ks += 2) {
                const int c0 = ((ks + 0) * 4 + lgrp) ^ k_swz_col;
                const int c1 = ((ks + 1) * 4 + lgrp) ^ k_swz_col;
                const uint2 ku0_0 = lds.k.k_u2[lcol     ][c0];
                const uint2 ku0_1 = lds.k.k_u2[lcol     ][c1];
                const uint2 ku1_0 = lds.k.k_u2[lcol + 16][c0];
                const uint2 ku1_1 = lds.k.k_u2[lcol + 16][c1];
                if constexpr (KV_NVFP4) {
                    qk0 = mfma_f16_k32_pair(__builtin_bit_cast(Fp16x4, ku0_0), __builtin_bit_cast(Fp16x4, ku0_1),
                                            q_fp[ks], q_fp[ks + 1], qk0);
                    qk1 = mfma_f16_k32_pair(__builtin_bit_cast(Fp16x4, ku1_0), __builtin_bit_cast(Fp16x4, ku1_1),
                                            q_fp[ks], q_fp[ks + 1], qk1);
                } else {
                    qk0 = mfma_bf16_k32_pair(__builtin_bit_cast(Bf16x4, ku0_0), __builtin_bit_cast(Bf16x4, ku0_1),
                                             q_bf[ks], q_bf[ks + 1], qk0);
                    qk1 = mfma_bf16_k32_pair(__builtin_bit_cast(Bf16x4, ku1_0), __builtin_bit_cast(Bf16x4, ku1_1),
                                             q_bf[ks], q_bf[ks + 1], qk1);
                }
            }

            // Online Softmax w/ causal-tile skip when entire tile <= cur_min_pos!
            const bool need_causal = (cur_tb + kTileKv - 1 > cur_min_pos);
            float sc0[4], sc1[4];
            bool  ok0[4], ok1[4];
            float m_tile = kNegInf;
            const int64_t kv0_base = cur_tb + lgrp * 4;
            const int64_t kv1_base = cur_tb + 16 + lgrp * 4;

            if (!need_causal) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    sc0[r] = qk0[r] * q_scale;
                    sc1[r] = qk1[r] * q_scale;
                    ok0[r] = my_req_active && isfinite(sc0[r]);
                    ok1[r] = my_req_active && isfinite(sc1[r]);
                    if (!ok0[r]) sc0[r] = kNegInf;
                    if (!ok1[r]) sc1[r] = kNegInf;
                    m_tile = fmaxf(m_tile, fmaxf(sc0[r], sc1[r]));
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    sc0[r] = qk0[r] * q_scale;
                    sc1[r] = qk1[r] * q_scale;
                    ok0[r] = my_req_active && (kv0_base + r <= my_pos) && isfinite(sc0[r]);
                    ok1[r] = my_req_active && (kv1_base + r <= my_pos) && isfinite(sc1[r]);
                    if (!ok0[r]) sc0[r] = kNegInf;
                    if (!ok1[r]) sc1[r] = kNegInf;
                    m_tile = fmaxf(m_tile, fmaxf(sc0[r], sc1[r]));
                }
            }
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 64));
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 32, 64));

            const float m_new = isfinite(m_tile) ? fmaxf(m_cur, m_tile) : m_cur;
            const float alpha = (m_cur == kNegInf || !isfinite(m_new)) ? 0.0f : hw_exp2(m_cur - m_new);

            float p0[4], p1[4];
            float sum_p = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                p0[r] = (ok0[r] && isfinite(m_new)) ? hw_exp2(sc0[r] - m_new) : 0.0f;
                p1[r] = (ok1[r] && isfinite(m_new)) ? hw_exp2(sc1[r] - m_new) : 0.0f;
                sum_p += p0[r] + p1[r];
            }
            sum_p += __shfl_xor(sum_p, 16, 64);
            sum_p += __shfl_xor(sum_p, 32, 64);
            if (my_req_active) {
                l_cur = fmaf(l_cur, alpha, sum_p);
                m_cur = m_new;
            }

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float ah = __shfl(alpha, lgrp * 4 + r, 64);
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) o_acc[nt][r] *= ah;
            }

            [[maybe_unused]] Fp16x4 pf0{}, pf1{};
            [[maybe_unused]] Bf16x4 pb0{}, pb1{};
            if constexpr (KV_NVFP4) {
                const Fp16x2 a01 = __builtin_amdgcn_cvt_pkrtz(p0[0], p0[1]);
                const Fp16x2 a23 = __builtin_amdgcn_cvt_pkrtz(p0[2], p0[3]);
                const Fp16x2 b01 = __builtin_amdgcn_cvt_pkrtz(p1[0], p1[1]);
                const Fp16x2 b23 = __builtin_amdgcn_cvt_pkrtz(p1[2], p1[3]);
                pf0 = Fp16x4{a01[0], a01[1], a23[0], a23[1]};
                pf1 = Fp16x4{b01[0], b01[1], b23[0], b23[1]};
            } else {
                const uint2 u0 = make_uint2(finite_f32x2_to_bf16x2_rne(p0[0], p0[1]),
                                            finite_f32x2_to_bf16x2_rne(p0[2], p0[3]));
                const uint2 u1 = make_uint2(finite_f32x2_to_bf16x2_rne(p1[0], p1[1]),
                                            finite_f32x2_to_bf16x2_rne(p1[2], p1[3]));
                pb0 = __builtin_bit_cast(Bf16x4, u0);
                pb1 = __builtin_bit_cast(Bf16x4, u1);
            }

            // Barrier A: all waves finished reading lds.k (QK(cur)) & lds.v_t_u2 (PV(prev))!
            __syncthreads();

            // Step 2: Load V(cur) into XOR-swizzled uint2 lds.v_t_u2 AND prefetch K(nxt) into lds.k!
            load_v_tile_swz(cur_ptok0, cur_vu);
            if (has_nxt) {
                load_k_tile(nxt_ptok0, nxt_vu);
            }

            // Barrier B: V(cur) and K(nxt) are both ready in disjoint LDS!
            __syncthreads();

            // Step 3: P(cur) @ V(cur) (reads lds.v_t_u2; 16x16x32 on gfx950!)
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int d_swz = swz_v_d(nt * 16 + lcol);
                const uint2 vu0 = lds.v_t_u2[lgrp    ][d_swz];
                const uint2 vu1 = lds.v_t_u2[lgrp + 4][d_swz];
                if constexpr (KV_NVFP4) {
                    o_acc[nt] = mfma_f16_k32_pair(pf0, pf1, __builtin_bit_cast(Fp16x4, vu0),
                                                  __builtin_bit_cast(Fp16x4, vu1), o_acc[nt]);
                } else {
                    o_acc[nt] = mfma_bf16_k32_pair(pb0, pb1, __builtin_bit_cast(Bf16x4, vu0),
                                                   __builtin_bit_cast(Bf16x4, vu1), o_acc[nt]);
                }
            }

            if (!has_nxt) break;
            cur_tb    = nxt_tb;
            cur_ptok0 = nxt_ptok0;
            cur_vu    = nxt_vu;
        }
        // Barrier before next request pass overwrites lds.k
        if (!all_same_req) __syncthreads();
    }

    const float my_inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int m_loc = lgrp * 4 + r;
        const int qr    = wave * 16 + m_loc;
        const int tk    = tok0 + (qr >> kGqaShift);
        if (tk < num_tokens) {
            const float inv_l   = __shfl(my_inv_l, m_loc, 64);
            const int hq        = hkv * GQA_RATIO + (qr & kGqaMask);
            const int64_t rbase = (int64_t(tk) * q_heads_local + hq) * 256 + lcol;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int64_t idx = rbase + nt * 16;
                const float g     = bf16_to_f32(gate_u16[idx]);
                out_u16[idx]      = f32_to_bf16_rne((o_acc[nt][r] * inv_l) * sigmoid_f32(g));
            }
        }
    }
}

template <bool IS_SPARSE, bool KV_NVFP4>
__global__ __launch_bounds__(256, 2)
void attn_paged_gqa_prefill_generic_kernel(
    const uint2*   __restrict__ q_u2,
    const uint2*   __restrict__ gate_u2,
    const void*    __restrict__ k_cache_ptr,
    const void*    __restrict__ v_cache_ptr,
    const int32_t* __restrict__ block_table,
    int32_t                     bt_stride,
    const int32_t* __restrict__ token_to_req_slot,
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ qsa_topk_indices,
    int32_t                     qsa_num_indices,
    uint2*         __restrict__ out_u2,
    int32_t                     q_heads_local,
    int32_t                     kv_heads_local
) {
    constexpr int   kTileKv = 16;
    constexpr float kNegInf = -__builtin_inff();

    const int tok       = int(blockIdx.x);
    const int hkv       = int(blockIdx.y);
    const int tid       = int(threadIdx.x);
    const int wave      = tid >> 6;
    const int lane      = tid & 63;
    const int gqa_ratio = q_heads_local / kv_heads_local;

    const int req_slot      = token_to_req_slot[tok];
    const int64_t max_pos   = positions[tok];
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    const int64_t dense_len  = (max_pos >= 0) ? ((max_pos < max_pos_bt) ? (max_pos + 1) : max_pos_bt) : 0;
    const int32_t* bt_row   = (req_slot >= 0) ? (block_table + int64_t(req_slot) * bt_stride) : nullptr;
    const int64_t total_len = (req_slot >= 0) ? (IS_SPARSE ? int64_t(qsa_num_indices) : dense_len) : 0;
    const int32_t* topk_row = IS_SPARSE ? (qsa_topk_indices + int64_t(tok) * qsa_num_indices) : nullptr;

    __shared__ uint2 s_k[kTileKv][64];
    __shared__ uint2 s_v[kTileKv][64];

    for (int q_base = 0; q_base < gqa_ratio; q_base += 4) {
        const int hq_in_grp = q_base + wave;
        const bool active_q = (hq_in_grp < gqa_ratio);
        const int hq        = hkv * gqa_ratio + hq_in_grp;

        float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;
        float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
        float m  = kNegInf, l = 0.f;

        if (active_q) {
            const uint2 qv = q_u2[(int64_t(tok) * q_heads_local + hq) * 64 + lane];
            q0 = bf16_lo_to_f32(qv.x) * kAttnScaleLog2E;
            q1 = bf16_hi_to_f32(qv.x) * kAttnScaleLog2E;
            q2 = bf16_lo_to_f32(qv.y) * kAttnScaleLog2E;
            q3 = bf16_hi_to_f32(qv.y) * kAttnScaleLog2E;
        }

        for (int64_t tile_base = 0; tile_base < total_len; tile_base += kTileKv) {
            int32_t my_phys = -1, my_off = 0;
            bool v_bit = false;
            if (lane < kTileKv) {
                const int64_t idx = tile_base + lane;
                if (idx < total_len) {
                    const int64_t pos_kv = IS_SPARSE ? int64_t(topk_row[idx]) : idx;
                    if (pos_kv >= 0 && pos_kv <= max_pos) {
                        const int64_t lblk = pos_kv >> 6;
                        if (lblk < bt_stride) {
                            const int32_t pblk = bt_row[lblk];
                            if (pblk >= 0) { my_phys = pblk; my_off = int32_t(pos_kv & 63); v_bit = true; }
                        }
                    }
                }
            }
            const uint32_t vmask = uint32_t(__ballot(v_bit) & 0xFFFFULL);
            if (vmask == 0u) continue;

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int u = wave * 4 + r;
                const int32_t pblk = __shfl(my_phys, u, 64);
                const int32_t poff = __shfl(my_off,  u, 64);
                if ((vmask >> u) & 1u) {
                    if constexpr (KV_NVFP4) {
                        const int64_t boff = (((int64_t(pblk) * kv_heads_local + hkv) * kKvBlockSize) + poff) * kKvNvfp4TokBytes;
                        const uint8_t* kt  = static_cast<const uint8_t*>(k_cache_ptr) + boff;
                        const uint8_t* vt  = static_cast<const uint8_t*>(v_cache_ptr) + boff;
                        Fp16x2 kh01, kh23, vh01, vh23;
                        nvfp4_unpack4_to_fp16x2(reinterpret_cast<const uint16_t*>(kt)[lane], fp8_pos_scale_to_fp16x2(kt[128 + (lane >> 2)]), kh01, kh23);
                        nvfp4_unpack4_to_fp16x2(reinterpret_cast<const uint16_t*>(vt)[lane], fp8_pos_scale_to_fp16x2(vt[128 + (lane >> 2)]), vh01, vh23);
                        s_k[u][lane] = make_uint2(finite_f32x2_to_bf16x2_rne(float(kh01[0]), float(kh01[1])),
                                                  finite_f32x2_to_bf16x2_rne(float(kh23[0]), float(kh23[1])));
                        s_v[u][lane] = make_uint2(finite_f32x2_to_bf16x2_rne(float(vh01[0]), float(vh01[1])),
                                                  finite_f32x2_to_bf16x2_rne(float(vh23[0]), float(vh23[1])));
                    } else {
                        const int64_t kv_off = (((int64_t(pblk) * kv_heads_local + hkv) * kKvBlockSize) + poff) * 64 + lane;
                        s_k[u][lane] = static_cast<const uint2*>(k_cache_ptr)[kv_off];
                        s_v[u][lane] = static_cast<const uint2*>(v_cache_ptr)[kv_off];
                    }
                }
            }
            __syncthreads();

            if (active_q) {
                float sc[kTileKv];
                float m_tile = kNegInf;
                #pragma unroll
                for (int u = 0; u < kTileKv; ++u) {
                    if (!((vmask >> u) & 1u)) { sc[u] = kNegInf; continue; }
                    const uint2 kv = s_k[u][lane];
                    const float s  = wave64_sum_dpp(fmaf(q0, bf16_lo_to_f32(kv.x),
                                                    fmaf(q1, bf16_hi_to_f32(kv.x),
                                                    fmaf(q2, bf16_lo_to_f32(kv.y), q3 * bf16_hi_to_f32(kv.y)))));
                    sc[u] = isfinite(s) ? s : kNegInf;
                    if (isfinite(sc[u])) m_tile = fmaxf(m_tile, sc[u]);
                }
                if (isfinite(m_tile)) {
                    const float m_new = fmaxf(m, m_tile);
                    const float alpha = (m == kNegInf || !isfinite(m_new)) ? 0.0f : hw_exp2(m - m_new);
                    l *= alpha; o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
                    m = m_new;
                }
                #pragma unroll
                for (int u = 0; u < kTileKv; ++u) {
                    if (!((vmask >> u) & 1u)) continue;
                    const uint2 vv = s_v[u][lane];
                    const float p  = (isfinite(sc[u]) && isfinite(m)) ? hw_exp2(sc[u] - m) : 0.0f;
                    l  += p;
                    o0 = fmaf(p, bf16_lo_to_f32(vv.x), o0);
                    o1 = fmaf(p, bf16_hi_to_f32(vv.x), o1);
                    o2 = fmaf(p, bf16_lo_to_f32(vv.y), o2);
                    o3 = fmaf(p, bf16_hi_to_f32(vv.y), o3);
                }
            }
            __syncthreads();
        }

        if (active_q) {
            const int64_t q_off = (int64_t(tok) * q_heads_local + hq) * 64 + lane;
            const float inv_l   = (l > 0.0f) ? (1.0f / l) : 0.0f;
            const uint2 gv      = gate_u2[q_off];
            const float r0 = (o0 * inv_l) * sigmoid_f32(bf16_lo_to_f32(gv.x));
            const float r1 = (o1 * inv_l) * sigmoid_f32(bf16_hi_to_f32(gv.x));
            const float r2 = (o2 * inv_l) * sigmoid_f32(bf16_lo_to_f32(gv.y));
            const float r3 = (o3 * inv_l) * sigmoid_f32(bf16_hi_to_f32(gv.y));
            out_u2[q_off] = make_uint2(f32x2_to_bf16x2_rne(r0, r1), f32x2_to_bf16x2_rne(r2, r3));
        }
    }
}

// ============================================================================
// Internal Dispatchers
// ============================================================================

template <bool IS_SPARSE, bool KV_NVFP4>
static inline void dispatch_prefill_gqa_impl(
    const void*    q_bf16,
    const void*    gate_bf16,
    const void*    k_cache,
    const void*    v_cache,
    const int32_t* block_table,
    int32_t        bt_stride,
    const int32_t* token_to_req_slot,
    const int64_t* positions,
    const int32_t* topk,
    int32_t        n_idx,
    void*          out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_heads_local,
    hipStream_t    stream
) {
    const int gqa_ratio      = q_heads_local / kv_heads_local;
    const uint4*    q_u4     = reinterpret_cast<const uint4*>(q_bf16);
    const uint16_t* gate_u16 = reinterpret_cast<const uint16_t*>(gate_bf16);
    uint16_t*       out_u16  = reinterpret_cast<uint16_t*>(out_bf16);

    if constexpr (!IS_SPARSE) {
        if ((q_heads_local % kv_heads_local) == 0 && num_tokens >= 8) {
            if (gqa_ratio == 8) {
                const dim3 grid(static_cast<unsigned>((num_tokens + 7) / 8), static_cast<unsigned>(kv_heads_local));
                attn_paged_gqa_prefill_dense_fa2_kernel<8, KV_NVFP4><<<grid, dim3(256), 0, stream>>>(
                    q_u4, gate_u16, k_cache, v_cache, block_table, bt_stride,
                    token_to_req_slot, positions, out_u16, num_tokens, q_heads_local, kv_heads_local);
                return;
            }
            if (gqa_ratio == 4) {
                const dim3 grid(static_cast<unsigned>((num_tokens + 15) / 16), static_cast<unsigned>(kv_heads_local));
                attn_paged_gqa_prefill_dense_fa2_kernel<4, KV_NVFP4><<<grid, dim3(256), 0, stream>>>(
                    q_u4, gate_u16, k_cache, v_cache, block_table, bt_stride,
                    token_to_req_slot, positions, out_u16, num_tokens, q_heads_local, kv_heads_local);
                return;
            }
            if (gqa_ratio == 2) {
                const dim3 grid(static_cast<unsigned>((num_tokens + 31) / 32), static_cast<unsigned>(kv_heads_local));
                attn_paged_gqa_prefill_dense_fa2_kernel<2, KV_NVFP4><<<grid, dim3(256), 0, stream>>>(
                    q_u4, gate_u16, k_cache, v_cache, block_table, bt_stride,
                    token_to_req_slot, positions, out_u16, num_tokens, q_heads_local, kv_heads_local);
                return;
            }
        }
    }

    const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(kv_heads_local));
    if ((q_heads_local % kv_heads_local) == 0) {
        if (gqa_ratio == 8) {
            attn_paged_gqa_prefill_wave64_mfma_kernel<8, IS_SPARSE, KV_NVFP4><<<grid, dim3(64), 0, stream>>>(
                q_u4, gate_u16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot,
                positions, topk, n_idx, out_u16, q_heads_local, kv_heads_local);
            return;
        }
        if (gqa_ratio == 4) {
            attn_paged_gqa_prefill_wave64_mfma_kernel<4, IS_SPARSE, KV_NVFP4><<<grid, dim3(64), 0, stream>>>(
                q_u4, gate_u16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot,
                positions, topk, n_idx, out_u16, q_heads_local, kv_heads_local);
            return;
        }
        if (gqa_ratio == 2) {
            attn_paged_gqa_prefill_wave64_mfma_kernel<2, IS_SPARSE, KV_NVFP4><<<grid, dim3(64), 0, stream>>>(
                q_u4, gate_u16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot,
                positions, topk, n_idx, out_u16, q_heads_local, kv_heads_local);
            return;
        }
    }

    attn_paged_gqa_prefill_generic_kernel<IS_SPARSE, KV_NVFP4><<<grid, dim3(256), 0, stream>>>(
        reinterpret_cast<const uint2*>(q_bf16), reinterpret_cast<const uint2*>(gate_bf16),
        k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, topk, n_idx,
        reinterpret_cast<uint2*>(out_bf16), q_heads_local, kv_heads_local);
}

template <bool KV_NVFP4, bool IS_SPARSE, bool SINGLE_PASS>
static inline void launch_decode_turbo_sel(
    const uint2*   q_u2,
    const uint2*   gate_u2,
    const void*    k_cache,
    const void*    v_cache,
    const int32_t* block_table,
    int32_t        bt_stride,
    const int32_t* token_to_req_slot,
    const int64_t* positions,
    const int32_t* topk,
    int32_t        n_idx,
    float*         split_m,
    float*         split_l,
    float*         split_o,
    uint2*         out_u2,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_heads_local,
    int32_t        splits,
    hipStream_t    stream
) {
    const int gqa_ratio = q_heads_local / kv_heads_local;
    const int sp_grid   = SINGLE_PASS ? 1 : splits;
    const int cu        = get_cached_cu_count();
    const bool nt_kv    = (num_tokens <= 4);

    #define LA_QSA_DEC(HQ_, NW_, GPK_, NT_) \
        attn_paged_gqa_decode_turbo_kernel<HQ_, NW_, SINGLE_PASS, IS_SPARSE, KV_NVFP4, NT_> \
            <<<grid, dim3(static_cast<unsigned>((NW_) * 64)), 0, stream>>>( \
                q_u2, gate_u2, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, \
                topk, n_idx, split_m, split_l, split_o, out_u2, q_heads_local, kv_heads_local, splits, GPK_)

    if ((q_heads_local % kv_heads_local) == 0 && gqa_ratio == 8) {
        const int64_t ctas_hq8 = int64_t(num_tokens) * kv_heads_local * sp_grid;
        if (num_tokens >= 12 || ctas_hq8 >= cu / 2) {
            const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(kv_heads_local),
                            static_cast<unsigned>(sp_grid));
            if (ctas_hq8 <= cu) {
                if (nt_kv) LA_QSA_DEC(8, 8, 1, true);
                else       LA_QSA_DEC(8, 8, 1, false);
            } else {
                if (nt_kv) LA_QSA_DEC(8, 4, 1, true);
                else       LA_QSA_DEC(8, 4, 1, false);
            }
            return;
        }
        const int64_t ctas_hq4 = int64_t(num_tokens) * (kv_heads_local * 2) * sp_grid;
        const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(kv_heads_local * 2),
                        static_cast<unsigned>(sp_grid));
        if (ctas_hq4 <= cu) {
            if (nt_kv) LA_QSA_DEC(4, 8, 2, true);
            else       LA_QSA_DEC(4, 8, 2, false);
        } else {
            if (nt_kv) LA_QSA_DEC(4, 4, 2, true);
            else       LA_QSA_DEC(4, 4, 2, false);
        }
        return;
    }

    if ((q_heads_local % kv_heads_local) == 0 && (gqa_ratio % 4) == 0) {
        const int gpkv = gqa_ratio / 4;
        const int64_t ctas = int64_t(num_tokens) * (kv_heads_local * gpkv) * sp_grid;
        const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(kv_heads_local * gpkv),
                        static_cast<unsigned>(sp_grid));
        if (ctas <= cu) {
            if (nt_kv) LA_QSA_DEC(4, 8, gpkv, true);
            else       LA_QSA_DEC(4, 8, gpkv, false);
        } else {
            if (nt_kv) LA_QSA_DEC(4, 4, gpkv, true);
            else       LA_QSA_DEC(4, 4, gpkv, false);
        }
        return;
    }

    if ((q_heads_local % kv_heads_local) == 0 && (gqa_ratio % 2) == 0) {
        const int gpkv = gqa_ratio / 2;
        const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(kv_heads_local * gpkv),
                        static_cast<unsigned>(sp_grid));
        if (nt_kv) LA_QSA_DEC(2, 4, gpkv, true);
        else       LA_QSA_DEC(2, 4, gpkv, false);
        return;
    }

    const int gpkv = (gqa_ratio > 0) ? gqa_ratio : 1;
    const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(q_heads_local),
                    static_cast<unsigned>(sp_grid));
    if (nt_kv) LA_QSA_DEC(1, 4, gpkv, true);
    else       LA_QSA_DEC(1, 4, gpkv, false);

    #undef LA_QSA_DEC
}

template <bool KV_NVFP4>
static inline void dispatch_decode_gqa_impl(
    const uint2*   q_u2,
    const uint2*   gate_u2,
    const void*    k_cache,
    const void*    v_cache,
    const int32_t* block_table,
    int32_t        bt_stride,
    const int32_t* token_to_req_slot,
    const int64_t* positions,
    const int32_t* qsa_topk_indices,
    int32_t        qsa_num_indices,
    float*         split_m,
    float*         split_l,
    float*         split_o,
    uint2*         out_u2,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_heads_local,
    int32_t        splits,
    bool           is_sparse,
    hipStream_t    stream
) {
    if (splits == 1) {
        if (is_sparse) {
            launch_decode_turbo_sel<KV_NVFP4, true, true>(
                q_u2, gate_u2, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
                qsa_topk_indices, qsa_num_indices, split_m, split_l, split_o, out_u2,
                num_tokens, q_heads_local, kv_heads_local, 1, stream);
        } else {
            launch_decode_turbo_sel<KV_NVFP4, false, true>(
                q_u2, gate_u2, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
                nullptr, 0, split_m, split_l, split_o, out_u2,
                num_tokens, q_heads_local, kv_heads_local, 1, stream);
        }
    } else {
        if (is_sparse) {
            launch_decode_turbo_sel<KV_NVFP4, true, false>(
                q_u2, gate_u2, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
                qsa_topk_indices, qsa_num_indices, split_m, split_l, split_o, out_u2,
                num_tokens, q_heads_local, kv_heads_local, splits, stream);
        } else {
            launch_decode_turbo_sel<KV_NVFP4, false, false>(
                q_u2, gate_u2, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
                nullptr, 0, split_m, split_l, split_o, out_u2,
                num_tokens, q_heads_local, kv_heads_local, splits, stream);
        }
        if (splits >= 8 && splits <= 256 && num_tokens <= 3) {
            const dim3 grid2(static_cast<unsigned>(num_tokens), static_cast<unsigned>(q_heads_local), 4u);
            attn_paged_gqa_stage2_reduce_gated_fast_kernel<<<grid2, dim3(256), 0, stream>>>(
                split_m, split_l, split_o,
                reinterpret_cast<const uint16_t*>(gate_u2), reinterpret_cast<uint16_t*>(out_u2),
                q_heads_local, splits);
        } else {
            const dim3 grid2(static_cast<unsigned>(num_tokens), static_cast<unsigned>(q_heads_local));
            attn_paged_gqa_stage2_reduce_gated_kernel<<<grid2, dim3(64), 0, stream>>>(
                split_m, split_l, split_o, gate_u2, out_u2, q_heads_local, splits);
        }
    }
}

} // namespace sybila_qsa_k

// ============================================================================
// Extern "C" Entry Points (Exact signatures matching include/sybila/ops.h)
// ============================================================================
namespace sybila::kernels::cdna {

void sybila_qsa_qkv_norm_rope_kv_insert(
    const void*    qkv_bf16,
    int32_t        qkv_rows,
    const void*    q_norm_w,
    const void*    k_norm_w,
    const float*   cos_sin,
    const int64_t* positions,
    const int64_t* mrope_pos_3d,
    const int64_t* rope_delta_dev,
    const int64_t* kv_slots,
    void*          k_cache,
    void*          v_cache,
    void*          q_out_bf16,
    void*          gate_out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_heads_local,
    int32_t        kv_nvfp4,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || q_heads_local < 0 || kv_heads_local < 0 ||
        (q_heads_local + 2 * kv_heads_local) <= 0) return;
    const dim3 grid(static_cast<unsigned>(num_tokens),
                    static_cast<unsigned>(q_heads_local + 2 * kv_heads_local));
    const dim3 block(64);
    const auto* qkv_u16 = reinterpret_cast<const uint16_t*>(qkv_bf16);
    const auto* qnw_u16 = reinterpret_cast<const uint16_t*>(q_norm_w);
    const auto* knw_u16 = reinterpret_cast<const uint16_t*>(k_norm_w);
    auto*       q_u16   = reinterpret_cast<uint16_t*>(q_out_bf16);
    auto*       g_u16   = reinterpret_cast<uint16_t*>(gate_out_bf16);

    if (mrope_pos_3d != nullptr) {
        if (kv_nvfp4) {
            sybila_qsa_k::attn_qkv_norm_rope_kv_insert_kernel<true, false, true><<<grid, block, 0, stream>>>(
                qkv_u16, qkv_rows, qnw_u16, knw_u16, cos_sin, positions, mrope_pos_3d, nullptr,
                kv_slots, k_cache, v_cache, q_u16, g_u16, q_heads_local, kv_heads_local);
        } else {
            sybila_qsa_k::attn_qkv_norm_rope_kv_insert_kernel<true, false, false><<<grid, block, 0, stream>>>(
                qkv_u16, qkv_rows, qnw_u16, knw_u16, cos_sin, positions, mrope_pos_3d, nullptr,
                kv_slots, k_cache, v_cache, q_u16, g_u16, q_heads_local, kv_heads_local);
        }
    } else if (rope_delta_dev != nullptr) {
        if (kv_nvfp4) {
            sybila_qsa_k::attn_qkv_norm_rope_kv_insert_kernel<false, true, true><<<grid, block, 0, stream>>>(
                qkv_u16, qkv_rows, qnw_u16, knw_u16, cos_sin, positions, nullptr, rope_delta_dev,
                kv_slots, k_cache, v_cache, q_u16, g_u16, q_heads_local, kv_heads_local);
        } else {
            sybila_qsa_k::attn_qkv_norm_rope_kv_insert_kernel<false, true, false><<<grid, block, 0, stream>>>(
                qkv_u16, qkv_rows, qnw_u16, knw_u16, cos_sin, positions, nullptr, rope_delta_dev,
                kv_slots, k_cache, v_cache, q_u16, g_u16, q_heads_local, kv_heads_local);
        }
    } else {
        if (kv_nvfp4) {
            sybila_qsa_k::attn_qkv_norm_rope_kv_insert_kernel<false, false, true><<<grid, block, 0, stream>>>(
                qkv_u16, qkv_rows, qnw_u16, knw_u16, cos_sin, positions, nullptr, nullptr,
                kv_slots, k_cache, v_cache, q_u16, g_u16, q_heads_local, kv_heads_local);
        } else {
            sybila_qsa_k::attn_qkv_norm_rope_kv_insert_kernel<false, false, false><<<grid, block, 0, stream>>>(
                qkv_u16, qkv_rows, qnw_u16, knw_u16, cos_sin, positions, nullptr, nullptr,
                kv_slots, k_cache, v_cache, q_u16, g_u16, q_heads_local, kv_heads_local);
        }
    }
}

void sybila_qsa_paged_gqa_gated(
    const void*    q_bf16,
    const void*    gate_bf16,
    const void*    k_cache,
    const void*    v_cache,
    const int32_t* block_table,
    int32_t        bt_stride,
    const int32_t* token_to_req_slot,
    const int64_t* positions,
    const int32_t* qsa_topk_indices,
    int32_t        qsa_num_indices,
    float*         split_m,
    float*         split_l,
    float*         split_o,
    void*          out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_heads_local,
    int32_t        num_splits,
    int32_t        kv_nvfp4,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || q_heads_local <= 0 || kv_heads_local <= 0 || bt_stride <= 0) return;
    int32_t splits = (num_splits > 1 && split_m != nullptr && split_l != nullptr && split_o != nullptr)
        ? num_splits : 1;
    if (splits > 65535) splits = 65535;
    // Dynamic cu_count-aware splits==1 auto-collapse (never exceeds caller num_splits!):
    // When base grid already saturates all CUs, skip Stage-2 reduce & split_m/l/o HBM traffic!
    if (splits > 1) {
        const int cu        = sybila_qsa_k::get_cached_cu_count();
        const int gqa_ratio = q_heads_local / kv_heads_local;
        int hq_est = 1;
        if ((q_heads_local % kv_heads_local) == 0 && gqa_ratio == 8) {
            hq_est = (num_tokens >= 12 || int64_t(num_tokens) * kv_heads_local * splits >= cu / 2) ? 8 : 4;
        } else if ((q_heads_local % kv_heads_local) == 0 && (gqa_ratio % 4) == 0) {
            hq_est = 4;
        } else if ((q_heads_local % kv_heads_local) == 0 && (gqa_ratio % 2) == 0) {
            hq_est = 2;
        }
        const int64_t base_ctas = int64_t(num_tokens) * (q_heads_local / hq_est);
        if (base_ctas >= cu) {
            splits = 1;
        } else if (base_ctas * splits > cu) {
            const int32_t sp_1x = static_cast<int32_t>(cu / base_ctas);
            const int32_t sp_2x = static_cast<int32_t>((int64_t(2) * cu) / base_ctas);
            if (sp_1x >= 2 && base_ctas * sp_1x >= (int64_t(cu) * 3) / 4) {
                splits = sp_1x;
            } else if (sp_2x >= 2 && splits > sp_2x) {
                splits = sp_2x;
            }
        }
    }
    const bool is_sparse = (qsa_topk_indices != nullptr && qsa_num_indices > 0);

    const uint2* q_u2    = reinterpret_cast<const uint2*>(q_bf16);
    const uint2* gate_u2 = reinterpret_cast<const uint2*>(gate_bf16);
    uint2*       out_u2  = reinterpret_cast<uint2*>(out_bf16);

    if (kv_nvfp4) {
        sybila_qsa_k::dispatch_decode_gqa_impl<true>(
            q_u2, gate_u2, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
            qsa_topk_indices, qsa_num_indices, split_m, split_l, split_o, out_u2,
            num_tokens, q_heads_local, kv_heads_local, splits, is_sparse, stream);
    } else {
        sybila_qsa_k::dispatch_decode_gqa_impl<false>(
            q_u2, gate_u2, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
            qsa_topk_indices, qsa_num_indices, split_m, split_l, split_o, out_u2,
            num_tokens, q_heads_local, kv_heads_local, splits, is_sparse, stream);
    }
}

void sybila_qsa_paged_gqa_prefill_gated(
    const void*    q_bf16,
    const void*    gate_bf16,
    const void*    k_cache,
    const void*    v_cache,
    const int32_t* block_table,
    int32_t        bt_stride,
    const int32_t* token_to_req_slot,
    const int64_t* positions,
    const int32_t* qsa_topk_indices,
    int32_t        qsa_num_indices,
    void*          out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_heads_local,
    int32_t        kv_nvfp4,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || q_heads_local <= 0 || kv_heads_local <= 0 || bt_stride <= 0) return;
    const bool is_sparse = (qsa_topk_indices != nullptr && qsa_num_indices > 0);
    if (kv_nvfp4) {
        if (is_sparse) {
            sybila_qsa_k::dispatch_prefill_gqa_impl<true, true>(
                q_bf16, gate_bf16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot,
                positions, qsa_topk_indices, qsa_num_indices, out_bf16,
                num_tokens, q_heads_local, kv_heads_local, stream);
        } else {
            sybila_qsa_k::dispatch_prefill_gqa_impl<false, true>(
                q_bf16, gate_bf16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot,
                positions, nullptr, 0, out_bf16,
                num_tokens, q_heads_local, kv_heads_local, stream);
        }
    } else {
        if (is_sparse) {
            sybila_qsa_k::dispatch_prefill_gqa_impl<true, false>(
                q_bf16, gate_bf16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot,
                positions, qsa_topk_indices, qsa_num_indices, out_bf16,
                num_tokens, q_heads_local, kv_heads_local, stream);
        } else {
            sybila_qsa_k::dispatch_prefill_gqa_impl<false, false>(
                q_bf16, gate_bf16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot,
                positions, nullptr, 0, out_bf16,
                num_tokens, q_heads_local, kv_heads_local, stream);
        }
    }
}

void sybila_qsa_paged_update(
    const void*    qk_idx_bf16,
    const void*    k_norm_w,
    const float*   cos_sin,
    const int64_t* positions,
    const int64_t* mrope_pos_3d,
    const int64_t* rope_delta_dev,
    const int32_t* token_to_req_slot,
    const int32_t* block_table,
    int32_t        bt_stride,
    void*          k_raw_ring,
    void*          k_comp_paged,
    int32_t        num_tokens,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || bt_stride <= 0) return;
    const dim3 grid(static_cast<unsigned>(num_tokens));
    const dim3 block(64);
    sybila_qsa_k::qsa_paged_compress_groups_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(qk_idx_bf16),
        reinterpret_cast<const uint16_t*>(k_norm_w),
        cos_sin, positions, mrope_pos_3d, rope_delta_dev,
        token_to_req_slot, block_table, bt_stride,
        reinterpret_cast<const uint16_t*>(k_raw_ring),
        reinterpret_cast<uint16_t*>(k_comp_paged));
    sybila_qsa_k::qsa_paged_update_ring_tail_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(qk_idx_bf16),
        positions, token_to_req_slot,
        reinterpret_cast<uint16_t*>(k_raw_ring),
        num_tokens);
}

void sybila_qsa_paged_select_decode(
    const void*    qk_idx_bf16,
    const void*    q_norm_w,
    const float*   cos_sin,
    const int64_t* positions,
    const int64_t* mrope_pos_3d,
    const int64_t* rope_delta_dev,
    const int32_t* token_to_req_slot,
    const int32_t* block_table,
    int32_t        bt_stride,
    const void*    k_comp_paged,
    int32_t*       out_topk_indices,
    void*          split_scratch,
    int32_t        num_tokens,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || bt_stride <= 0) return;
    const auto* qk_u16  = reinterpret_cast<const uint16_t*>(qk_idx_bf16);
    const auto* qnw_u16 = reinterpret_cast<const uint16_t*>(q_norm_w);
    const auto* kc_u4   = reinterpret_cast<const uint4*>(k_comp_paged);

    const int32_t cu = sybila_qsa_k::get_cached_cu_count();

    // Decode fast path (T <= 32): Wave C3 exact 10-bit histogram + L2 score fast-compact (T<=8, nc<=4096)
    // + 2x-CU parallel MFMA filter for >16K context!
    // Caller scratch capacity: d_qsa_scratch >= 128 KiB/tok (T<=8) or >= 64 KiB/tok (9<=T<=32).
    if (split_scratch != nullptr && num_tokens <= 32) {
        const int32_t hist_ints = num_tokens * 1024;
        sybila_qsa_k::qsa_idx_zero_hist_kernel<<<
            dim3(static_cast<unsigned>((hist_ints + 255) / 256)), dim3(256), 0, stream>>>(
            reinterpret_cast<int32_t*>(split_scratch), hist_ints);

        const int32_t total_ctas = cu * 2; // 2 CTAs/CU runtime-scaled!
        // Guaranteed use_scores == 1 for ALL tokens (100% hipGraph-safe) -> skip no-op Pass 3!
        const bool guaranteed_use_scores =
            (num_tokens <= 8) && (int64_t(bt_stride) * sybila_qsa_k::kQsaGroupsPerKvBlock <= 4096LL);

        if (num_tokens == 1) {
            const dim3 scan_gr(static_cast<unsigned>(total_ctas), 1u);
            sybila_qsa_k::qsa_idx_mfma_scan_kernel<1, false><<<scan_gr, dim3(256), 0, stream>>>(
                qk_u16, qnw_u16, cos_sin, positions, mrope_pos_3d, rope_delta_dev,
                token_to_req_slot, block_table, bt_stride, kc_u4, split_scratch, num_tokens, total_ctas);
            sybila_qsa_k::qsa_idx_cut_and_fastcompact_kernel<<<dim3(1u), dim3(256), 0, stream>>>(
                positions, token_to_req_slot, bt_stride, split_scratch, out_topk_indices, num_tokens);
            if (!guaranteed_use_scores) {
                sybila_qsa_k::qsa_idx_mfma_scan_kernel<1, true><<<scan_gr, dim3(256), 0, stream>>>(
                    qk_u16, qnw_u16, cos_sin, positions, mrope_pos_3d, rope_delta_dev,
                    token_to_req_slot, block_table, bt_stride, kc_u4, split_scratch, num_tokens, total_ctas);
            }
        } else {
            // Batch 2..32 tokens into 4-token groups (16 MFMA rows/group -> eliminates NT_CAP=1 cliff!)
            const int32_t num_groups   = (num_tokens + 3) / 4;
            const int32_t ctas_per_grp = (total_ctas + num_groups - 1) / num_groups;
            const dim3 scan_gr(static_cast<unsigned>(ctas_per_grp), static_cast<unsigned>(num_groups));
            sybila_qsa_k::qsa_idx_mfma_scan_kernel<4, false><<<scan_gr, dim3(256), 0, stream>>>(
                qk_u16, qnw_u16, cos_sin, positions, mrope_pos_3d, rope_delta_dev,
                token_to_req_slot, block_table, bt_stride, kc_u4, split_scratch, num_tokens, ctas_per_grp);
            sybila_qsa_k::qsa_idx_cut_and_fastcompact_kernel<<<dim3(static_cast<unsigned>(num_tokens)), dim3(256), 0, stream>>>(
                positions, token_to_req_slot, bt_stride, split_scratch, out_topk_indices, num_tokens);
            if (!guaranteed_use_scores) {
                sybila_qsa_k::qsa_idx_mfma_scan_kernel<4, true><<<scan_gr, dim3(256), 0, stream>>>(
                    qk_u16, qnw_u16, cos_sin, positions, mrope_pos_3d, rope_delta_dev,
                    token_to_req_slot, block_table, bt_stride, kc_u4, split_scratch, num_tokens, ctas_per_grp);
            }
        }

        sybila_qsa_k::qsa_idx_finalize_top512_kernel<<<dim3(static_cast<unsigned>(num_tokens)), dim3(256), 0, stream>>>(
            qk_u16, qnw_u16, cos_sin, positions, mrope_pos_3d, rope_delta_dev,
            token_to_req_slot, block_table, bt_stride, kc_u4, split_scratch, out_topk_indices, num_tokens);
        return;
    }

    // Prefill zero-score-write 32-tok/CTA MFMA path (T > 32, uses GpuContext's 32 MiB indexer_scratch!):
    // Just 4 launches total for T=4096 (0 rocBLAS, 0 gather_k_tile, 0 1GB score writes)!
    if (split_scratch != nullptr && num_tokens > 32) {
        constexpr int32_t kMaxChunk = 4096;
        // Guarantee <= 32,768 groups/CTA (<< 65,535 uint16_t packed half-word limit in s_hist_u32)!
        const int32_t min_ctas_u16 = (bt_stride + 2047) / 2048;
        for (int32_t tok_off = 0; tok_off < num_tokens; tok_off += kMaxChunk) {
            const int32_t C = ((num_tokens - tok_off) < kMaxChunk) ? (num_tokens - tok_off) : kMaxChunk;
            const int32_t num_groups = (C + 31) / 32;
            int32_t ctas_per_grp = (num_groups >= cu) ? 1 : (((cu * 2) + num_groups - 1) / num_groups);
            if (ctas_per_grp < min_ctas_u16) ctas_per_grp = min_ctas_u16;
            if (ctas_per_grp > 64)           ctas_per_grp = 64;
            if (ctas_per_grp < 1)            ctas_per_grp = 1;

            if (ctas_per_grp > 1) {
                const auto L = sybila_qsa_k::make_qsa_prefill_layout(split_scratch, C);
                (void)hipMemsetAsync(L.g_hist, 0, static_cast<size_t>(C) * 256ULL * sizeof(int32_t), stream);
            }

            const dim3 grid_pf(static_cast<unsigned>(ctas_per_grp), static_cast<unsigned>(num_groups));
            sybila_qsa_k::qsa_prefill_mfma_32tok_kernel<false><<<grid_pf, dim3(256), 0, stream>>>(
                qk_u16, qnw_u16, cos_sin, positions, mrope_pos_3d, rope_delta_dev,
                token_to_req_slot, block_table, bt_stride, kc_u4, split_scratch,
                out_topk_indices, tok_off, C, ctas_per_grp);
            sybila_qsa_k::qsa_prefill_cut_kernel<<<dim3(static_cast<unsigned>(C)), dim3(256), 0, stream>>>(
                positions, token_to_req_slot, bt_stride, split_scratch,
                out_topk_indices, tok_off, C);
            sybila_qsa_k::qsa_prefill_mfma_32tok_kernel<true><<<grid_pf, dim3(256), 0, stream>>>(
                qk_u16, qnw_u16, cos_sin, positions, mrope_pos_3d, rope_delta_dev,
                token_to_req_slot, block_table, bt_stride, kc_u4, split_scratch,
                out_topk_indices, tok_off, C, ctas_per_grp);
            sybila_qsa_k::qsa_prefill_finalize_kernel<<<dim3(static_cast<unsigned>(C)), dim3(256), 0, stream>>>(
                qk_u16, qnw_u16, cos_sin, positions, mrope_pos_3d, rope_delta_dev,
                token_to_req_slot, block_table, bt_stride, kc_u4, split_scratch,
                out_topk_indices, tok_off, C);
        }
        return;
    }

    sybila_qsa_k::qsa_paged_select_decode_fallback_kernel<<<
        dim3(static_cast<unsigned>(num_tokens)), dim3(256), 0, stream>>>(
        qk_u16, qnw_u16, cos_sin, positions, mrope_pos_3d, rope_delta_dev,
        token_to_req_slot, block_table, bt_stride, kc_u4, out_topk_indices);
}

void sybila_qsa_prepare_q_norm_bf16(
    const void*    qk_idx_bf16,
    const void*    q_norm_w,
    const float*   cos_sin,
    const int64_t* positions,
    const int64_t* mrope_pos_3d,
    const int64_t* rope_delta_dev,
    void*          q_idx_norm_bf16,
    int32_t        num_tokens,
    hipStream_t    stream
) {
    if (num_tokens <= 0) return;
    sybila_qsa_k::qsa_prepare_q_norm_bf16_kernel<<<
        dim3(static_cast<unsigned>(num_tokens), 4u), dim3(64), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(qk_idx_bf16),
        reinterpret_cast<const uint16_t*>(q_norm_w),
        cos_sin, positions, mrope_pos_3d, rope_delta_dev,
        reinterpret_cast<uint16_t*>(q_idx_norm_bf16));
}

void sybila_qsa_gather_k_tile_bf16(
    const void*    k_comp_paged,
    const int32_t* block_table,
    int32_t        bt_stride,
    int32_t        req_slot,
    int32_t        g_start,
    int32_t        g_count,
    void*          k_tile_bf16,
    hipStream_t    stream
) {
    if (g_count <= 0 || bt_stride <= 0 || req_slot < 0) return;
    const dim3 grid(static_cast<unsigned>((g_count + 3) / 4));
    sybila_qsa_k::qsa_gather_k_tile_bf16_kernel<<<grid, dim3(64), 0, stream>>>(
        reinterpret_cast<const uint4*>(k_comp_paged),
        block_table, bt_stride, req_slot, g_start, g_count,
        reinterpret_cast<uint4*>(k_tile_bf16));
}

void sybila_qsa_reduce_merge_topk512(
    const float*   scores_4h_f32,
    const int64_t* positions,
    int32_t        T_tile,
    int32_t        g_start,
    int32_t        g_count,
    int32_t        is_first_tile,
    int32_t        finalize_to_out,
    float*         run_top_val,
    int32_t*       run_top_idx,
    int32_t*       out_topk_indices,
    hipStream_t    stream
) {
    if (T_tile <= 0 || g_count < 0) return;
    sybila_qsa_k::qsa_reduce_merge_topk512_turbo_kernel<<<
        dim3(static_cast<unsigned>(T_tile)), dim3(256), 0, stream>>>(
        scores_4h_f32, positions, g_start, g_count,
        is_first_tile, finalize_to_out,
        run_top_val, run_top_idx, out_topk_indices);
}

} // namespace sybila::kernels::cdna

