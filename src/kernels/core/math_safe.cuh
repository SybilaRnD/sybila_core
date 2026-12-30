#pragma once

// ============================================================================
// sybila_core: NaN/Inf/FTZ-Safe Wave32 + Wave64 Device Math & Reductions
// IRON RULE: Strictly IEEE-754 RNE (NO -ffast-math, NO FTZ assumptions!).
// ============================================================================

#include "kernels/core/arch_traits.cuh"

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila::kernels::core {

// ----------------------------------------------------------------------------
// IEEE-754 RNE BF16 <-> FP32 Conversions (NaN-preserving quiet NaN)
// ----------------------------------------------------------------------------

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
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rne(float a, float b) {
    uint32_t ua = __builtin_bit_cast(uint32_t, a);
    uint32_t ub = __builtin_bit_cast(uint32_t, b);
    if ((ua & 0x7FFFFFFFu) > 0x7F800000u) {
        ua = (ua | 0x00400000u);
    } else {
        ua += 0x7FFFu + ((ua >> 16) & 1u);
    }
    if ((ub & 0x7FFFFFFFu) > 0x7F800000u) {
        ub = (ub | 0x00400000u);
    } else {
        ub += 0x7FFFu + ((ub >> 16) & 1u);
    }
    return (ua >> 16) | (ub & 0xFFFF0000u);
}

// ----------------------------------------------------------------------------
// Portable Wave64 + Wave32 Warp & Block Reductions
// ----------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = kWarpSize >> 1; off >= 1; off >>= 1) {
        v += __shfl_xor(v, off, kWarpSize);
    }
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = kWarpSize >> 1; off >= 1; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, kWarpSize));
    }
    return v;
}

__device__ __forceinline__ uint32_t warp_sum_u32(uint32_t v) {
    #pragma unroll
    for (int off = kWarpSize >> 1; off >= 1; off >>= 1) {
        v += __shfl_xor(v, off, kWarpSize);
    }
    return v;
}

// Block sum over BlockSize threads (s_wave must have >= kWavesPerBlock<BlockSize> floats, e.g. [8]).
template <int BlockSize>
__device__ __forceinline__ float block_sum_f32(float v, float* s_wave) {
    constexpr int kWaves = kWavesPerBlock<BlockSize>;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> kWarpShift;
    const int lane = tid & kWarpMask;
    const float ws = warp_sum_f32(v);
    if (lane == 0) s_wave[wave] = ws;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWaves; ++w) {
        tot += s_wave[w];
    }
    __syncthreads();
    return tot;
}

// Block max over BlockSize threads (s_wave must have >= kWavesPerBlock<BlockSize> floats, e.g. [8]).
template <int BlockSize>
__device__ __forceinline__ float block_max_f32(float v, float* s_wave) {
    constexpr int kWaves = kWavesPerBlock<BlockSize>;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> kWarpShift;
    const int lane = tid & kWarpMask;
    const float wm = warp_max_f32(v);
    if (lane == 0) s_wave[wave] = wm;
    __syncthreads();
    float m = s_wave[0];
    #pragma unroll
    for (int w = 1; w < kWaves; ++w) {
        m = fmaxf(m, s_wave[w]);
    }
    __syncthreads();
    return m;
}

// ----------------------------------------------------------------------------
// NaN-Safe Activations & Monotonic Float Ordering
// ----------------------------------------------------------------------------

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

// IEEE-754 order-preserving uint32 encoding (NaN maps to 0 so NaN NEVER beats a finite value!).
__device__ __forceinline__ uint32_t f32_to_ordered_u32_nan_low(float v) {
    if (isnan(v)) return 0u;
    const uint32_t u = __builtin_bit_cast(uint32_t, v);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

} // namespace sybila::kernels::core
