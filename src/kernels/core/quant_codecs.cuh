#pragma once

// ============================================================================
// sybila_core: OCP Quantization Codecs (MXFP4 E2M1, FP8 E4M3FN, UE8M0, NVFP4)
// IRON RULE: Strictly FTZ=0 safe, IEEE-754 RNE, ZERO gfx90a-only inline ASM.
// ISA-specializable via arch_traits.cuh (kHasNativeFp8 / kHasNativeMxfp4).
// ============================================================================

#include "kernels/core/arch_traits.cuh"

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila::kernels::core {

// ----------------------------------------------------------------------------
// OCP UE8M0 Scale Decode (256/256 exact, FTZ=0 safe):
//   s == 0      -> 2^-127 (0x00400000u)
//   s == 255    -> qNaN   (0x7FC00000u)
//   s in 1..254 -> 2^(s - 127) (s << 23)
// ----------------------------------------------------------------------------
__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
    const uint32_t bits = (s == 0u)
        ? 0x00400000u
        : ((s == 255u) ? 0x7FC00000u : (static_cast<uint32_t>(s) << 23));
    return __builtin_bit_cast(float, bits);
}

// ----------------------------------------------------------------------------
// OCP FP8 E4M3FN Decode -> FP32 (256/256 bit-exact: normals, subnormals, +-0, NaN)
// ----------------------------------------------------------------------------
__device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t b) {
    if ((b & 0x7Fu) == 0x7Fu) {
        const uint32_t qnan = 0x7FC00000u;
        return __builtin_bit_cast(float, qnan);
    }
    constexpr float kTwoPow120 = 1.3292279957849158729038070602803e36f;
    const uint32_t f = ((static_cast<uint32_t>(b) & 0x80u) << 24) |
                       ((static_cast<uint32_t>(b) & 0x7Fu) << 20);
    return __builtin_bit_cast(float, f) * kTwoPow120;
}

// ----------------------------------------------------------------------------
// OCP FP8 E4M3FN Encode <- FP32 (RNE clamp to [-448.0, 448.0], NaN -> 0x7F)
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3fn_rne(float x) {
    const uint32_t u    = __builtin_bit_cast(uint32_t, x);
    const uint8_t  sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu); // NaN
    float ax = __builtin_bit_cast(float, abs_u);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (ax == 0.0f)   return sign;

    // Subnormal E4M3FN range: [0, 2^-6) = [0, 0.015625), step = 2^-9
    if (ax < 0.015625f) {
        const float scaled = ax * 512.0f; // in [0, 8)
        const uint32_t m = static_cast<uint32_t>(rintf(scaled));
        if (m >= 8u) return static_cast<uint8_t>(sign | 0x08u); // rounded up to min normal
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }

    // Normal E4M3FN range: exp_bias = 7 (FP32 bias = 127 => delta = 120)
    int32_t exp_unbiased = static_cast<int32_t>((abs_u >> 23) & 0xFFu) - 127;
    uint32_t mant23 = abs_u & 0x7FFFFFu;
    // Round 23-bit mantissa to 3-bit mantissa with RNE
    uint32_t round_bit = (mant23 >> 19) & 1u;
    uint32_t sticky    = mant23 & 0x7FFFFu;
    uint32_t m3        = (mant23 >> 20) & 7u;
    if (round_bit && (sticky != 0u || (m3 & 1u))) {
        ++m3;
        if (m3 == 8u) {
            m3 = 0u;
            ++exp_unbiased;
        }
    }
    int32_t e4 = exp_unbiased + 7;
    if (e4 > 15 || (e4 == 15 && m3 == 7u)) {
        return static_cast<uint8_t>(sign | 0x7Eu); // saturate to 448.0
    }
    if (e4 <= 0) return sign;
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e4) << 3) | m3);
}

// ----------------------------------------------------------------------------
// OCP MXFP4 / NVFP4 E2M1 Nibble Decode -> FP32 (16/16 bit-exact!)
//   mag: 0->0.0, 1->0.5, 2->1.0, 3->1.5, 4->2.0, 5->3.0, 6->4.0, 7->6.0
// ----------------------------------------------------------------------------
__device__ __forceinline__ float fp4_e2m1_to_f32(uint8_t nib) {
    static constexpr float kLut[8] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
    };
    const float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ void fp4_e2m1_pair_to_f32(uint8_t byte, float& lo, float& hi) {
    lo = fp4_e2m1_to_f32(byte & 0x0Fu);
    hi = fp4_e2m1_to_f32(byte >> 4);
}

// Encode FP32 value -> 4-bit E2M1 nibble (nearest-even tie-breaking on midpoints)
__device__ __forceinline__ uint8_t f32_to_fp4_e2m1_rne(float x) {
    const uint8_t sign = (x < 0.0f || (__builtin_bit_cast(uint32_t, x) & 0x80000000u)) ? 8u : 0u;
    const float ax = fabsf(x);
    uint8_t mag = 0u;
    if      (ax <= 0.25f) mag = 0u; // tie at 0.25 -> 0 (even)
    else if (ax <  0.75f) mag = 1u; // tie at 0.75 -> 1.0 (even, mag=2)
    else if (ax <= 1.25f) mag = 2u; // tie at 1.25 -> 1.0 (even)
    else if (ax <  1.75f) mag = 3u; // tie at 1.75 -> 2.0 (even, mag=4)
    else if (ax <= 2.50f) mag = 4u; // tie at 2.50 -> 2.0 (even)
    else if (ax <  3.50f) mag = 5u; // tie at 3.50 -> 4.0 (even, mag=6)
    else if (ax <= 5.00f) mag = 6u; // tie at 5.00 -> 4.0 (even)
    else                  mag = 7u; // saturate at 6.0
    return static_cast<uint8_t>(sign | mag);
}

} // namespace sybila::kernels::core
