#pragma once

// ============================================================================
// sybila_core: Tier-1/2 Proto-CDNA Wave64 Intrinsics & Vector Helpers
// Include ONLY from src/kernels/arch/{cdna,gfx90a,gfx942,gfx950}/ (NEVER from
// Tier-0 generic/, preserving 100% pure-HIP Wave32+Wave64 portability).
// ============================================================================

#include "kernels/core/arch_traits.cuh"
#include "kernels/core/math_safe.cuh"

#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila::kernels::cdna_core {

using U32x2 = uint32_t __attribute__((ext_vector_type(2)));
using U32x4 = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ void wave_drain_vmcnt() {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}

// Fast 1-instruction CDNA BF16x2 pack via v_perm_b32 (exact IEEE-754 RNE, NaN-safe)
__device__ __forceinline__ uint32_t f32x2_to_bf16x2_perm(float a, float b) {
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

__device__ __forceinline__ void unpack_u4_bf16_to_f32(uint4 v, float out[8]) {
    out[0] = core::bf16_lo_to_f32(v.x);
    out[1] = core::bf16_hi_to_f32(v.x);
    out[2] = core::bf16_lo_to_f32(v.y);
    out[3] = core::bf16_hi_to_f32(v.y);
    out[4] = core::bf16_lo_to_f32(v.z);
    out[5] = core::bf16_hi_to_f32(v.z);
    out[6] = core::bf16_lo_to_f32(v.w);
    out[7] = core::bf16_hi_to_f32(v.w);
}

__device__ __forceinline__ uint4 pack_f32_to_u4_bf16(const float in[8]) {
    return make_uint4(
        f32x2_to_bf16x2_perm(in[0], in[1]),
        f32x2_to_bf16x2_perm(in[2], in[3]),
        f32x2_to_bf16x2_perm(in[4], in[5]),
        f32x2_to_bf16x2_perm(in[6], in[7]));
}

__device__ __forceinline__ float dot8_bf16_u4(uint4 a, uint4 b) {
    float s = core::bf16_lo_to_f32(a.x) * core::bf16_lo_to_f32(b.x);
    s = fmaf(core::bf16_hi_to_f32(a.x), core::bf16_hi_to_f32(b.x), s);
    s = fmaf(core::bf16_lo_to_f32(a.y), core::bf16_lo_to_f32(b.y), s);
    s = fmaf(core::bf16_hi_to_f32(a.y), core::bf16_hi_to_f32(b.y), s);
    s = fmaf(core::bf16_lo_to_f32(a.z), core::bf16_lo_to_f32(b.z), s);
    s = fmaf(core::bf16_hi_to_f32(a.z), core::bf16_hi_to_f32(b.z), s);
    s = fmaf(core::bf16_lo_to_f32(a.w), core::bf16_lo_to_f32(b.w), s);
    s = fmaf(core::bf16_hi_to_f32(a.w), core::bf16_hi_to_f32(b.w), s);
    return s;
}

// Optional nontemporal load template (compile-time NT=true emits glc+slc; NT=false cached load)
template <bool NT, typename T>
__device__ __forceinline__ T load_opt(const T* p) {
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

// Wave64 DPP Reductions
__device__ __forceinline__ float readlane_f32(float v, int src_lane) {
    return __builtin_bit_cast(
        float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), src_lane));
}

template <int DppCtrl>
__device__ __forceinline__ float dpp_mov_f32(float v) {
    return __builtin_bit_cast(
        float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), DppCtrl, 0xF, 0xF, true));
}

__device__ __forceinline__ float row16_sum_dpp(float v) {
    v += dpp_mov_f32<0x0B1>(v); // quad_perm [1,0,3,2] (xor 1)
    v += dpp_mov_f32<0x04E>(v); // quad_perm [2,3,0,1] (xor 2)
    v += dpp_mov_f32<0x141>(v); // row_half_mirror (symmetric, 0 OOB lanes)
    v += dpp_mov_f32<0x140>(v); // row_mirror (symmetric, 0 OOB lanes)
    return v;
}

__device__ __forceinline__ float row16_max_dpp(float v) {
    v = fmaxf(v, dpp_mov_f32<0x0B1>(v));
    v = fmaxf(v, dpp_mov_f32<0x04E>(v));
    v = fmaxf(v, dpp_mov_f32<0x141>(v));
    v = fmaxf(v, dpp_mov_f32<0x140>(v));
    return v;
}

__device__ __forceinline__ float wave64_sum_dpp(float v) {
    v = row16_sum_dpp(v);
    const float r0 = readlane_f32(v, 0);
    const float r1 = readlane_f32(v, 16);
    const float r2 = readlane_f32(v, 32);
    const float r3 = readlane_f32(v, 48);
    return (r0 + r1) + (r2 + r3);
}

__device__ __forceinline__ float wave64_max_dpp(float v) {
    v = row16_max_dpp(v);
    const float r0 = readlane_f32(v, 0);
    const float r1 = readlane_f32(v, 16);
    const float r2 = readlane_f32(v, 32);
    const float r3 = readlane_f32(v, 48);
    return fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
}

} // namespace sybila::kernels::cdna_core
