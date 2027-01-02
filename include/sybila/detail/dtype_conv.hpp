#pragma once

// ============================================================================
// sybila_core: Canonical Pure-CPU Dtype Converters & Alignment Primitives
// Strictly IEEE-754 RNE (NO -ffast-math, 0% HIP dependency).
// ============================================================================

#include "sybila/types.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace sybila {

inline constexpr size_t align_up(size_t n, size_t a) noexcept {
    return (n + a - 1) & ~(a - 1);
}

// Exact IEEE-754 FP16 (binary16) -> FP32
inline float f16_to_f32_cpu(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    uint32_t u = 0;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            const float v = std::ldexp(static_cast<float>(m), -24);
            return s ? -v : v;
        }
    } else if (e == 31u) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Exact OCP FP8 E4M3FN -> FP32
inline float fp8_e4m3fn_to_f32_cpu(uint8_t b) noexcept {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp  = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp == 0u) {
        if (mant == 0u) return sign ? -0.0f : 0.0f;
        const float v = std::ldexp(static_cast<float>(mant), -9);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) {
        return std::nanf("");
    }
    const float v = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    return sign ? -v : v;
}

// Bit-exact integer IEEE-754 F32 -> OCP E4M3FN RNE (immune to host FE_* rounding mode).
// NanToZero=false returns 0x7F on NaN (matching torch.float8_e4m3fn);
// NanToZero=true clamps NaN to signed zero (safe for quantized weight prepack).
template <bool NanToZero = false>
inline uint8_t f32_to_e4m3fn_rne_cpu(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint8_t sign   = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return NanToZero ? sign : 0x7Fu;
    }
    if (abs_u == 0u) return sign;
    if (abs_u >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu); // >= 448.0 -> max finite 0x7E
    const int32_t e_biased = static_cast<int32_t>(abs_u >> 23) - 120;
    if (e_biased >= 1) {
        const uint32_t mant23 = abs_u & 0x007FFFFFu;
        const uint32_t m3     = mant23 >> 20;
        const uint32_t rem    = mant23 & 0x000FFFFFu;
        uint32_t code = (static_cast<uint32_t>(e_biased) << 3) | m3;
        if (rem > 0x00080000u || (rem == 0x00080000u && (code & 1u))) ++code;
        if (code > 0x7Eu) code = 0x7Eu;
        return static_cast<uint8_t>(sign | code);
    }
    // Subnormal: multiples of 2^-9 -> code 0..7 (exact round-to-nearest-even)
    const float scaled = std::fabs(x) * 512.0f;
    const float fl     = std::floor(scaled);
    const float frac   = scaled - fl;
    int ki = static_cast<int>(fl);
    if (frac > 0.5f || (frac == 0.5f && (ki & 1))) ++ki;
    if (ki <= 0) return sign;
    if (ki >= 8) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(ki));
}

inline uint8_t f32_scale_to_ue8m0_cpu(float s) noexcept {
    if (!std::isfinite(s) || s <= 0.0f) return 0u;
    uint32_t u = 0;
    std::memcpy(&u, &s, sizeof(u));
    uint32_t exp = (u + 0x007FFFFFu) >> 23;
    if (exp < 1u) exp = 1u;
    if (exp > 254u) exp = 254u;
    return static_cast<uint8_t>(exp);
}

inline float ue8m0_inv_f32_cpu(uint8_t s_u8) noexcept {
    if (s_u8 == 0u) return 0.0f;
    return std::ldexp(1.0f, 127 - static_cast<int>(s_u8));
}

inline void convert_raw_to_bf16_cpu(const uint8_t* src, DType dt, uint16_t* dst, size_t n) noexcept {
    if (n == 0) return;
    if (dt == DType::kBF16) {
        std::memcpy(dst, src, n * 2);
    } else if (dt == DType::kFP32) {
        const auto* fp = reinterpret_cast<const float*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_rne_cpu(fp[i]);
    } else if (dt == DType::kFP16) {
        const auto* hp = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_rne_cpu(f16_to_f32_cpu(hp[i]));
    } else if (dt == DType::kFP8_E4M3FN) {
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_rne_cpu(fp8_e4m3fn_to_f32_cpu(src[i]));
    } else {
        std::memset(dst, 0, n * 2);
    }
}

inline void convert_raw_to_f32_cpu(const uint8_t* src, DType dt, float* dst, size_t n) noexcept {
    if (n == 0) return;
    if (dt == DType::kFP32) {
        std::memcpy(dst, src, n * 4);
    } else if (dt == DType::kBF16) {
        const auto* bp = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32_cpu(bp[i]);
    } else if (dt == DType::kFP16) {
        const auto* hp = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = f16_to_f32_cpu(hp[i]);
    } else if (dt == DType::kFP8_E4M3FN) {
        for (size_t i = 0; i < n; ++i) dst[i] = fp8_e4m3fn_to_f32_cpu(src[i]);
    } else {
        std::memset(dst, 0, n * 4);
    }
}

} // namespace sybila
