#pragma once

// ============================================================================
// sybila_core: Compile-Time GPU Architecture Traits (Multi-Rack HIP Core)
// Supports CDNA2 (gfx90a), CDNA3 (gfx942), CDNA4 (gfx950), RDNA3/4 (gfx11/12).
// ZERO inline ASM — safe for every AMDGPU target and host translation unit.
// ============================================================================

#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila::kernels::core {

#if defined(__AMDGCN_WAVEFRONT_SIZE__)
inline constexpr int kWarpSize = __AMDGCN_WAVEFRONT_SIZE__;
#elif defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)
inline constexpr int kWarpSize = 32;
#else
inline constexpr int kWarpSize = 64;
#endif

inline constexpr int kWarpMask  = kWarpSize - 1;
inline constexpr int kWarpShift = (kWarpSize == 64) ? 6 : 5;
inline constexpr int kLdsBytes  = 65536;

#if defined(__gfx90a__)
inline constexpr bool kIsCdna2 = true;
#else
inline constexpr bool kIsCdna2 = false;
#endif

#if defined(__gfx942__) || defined(__gfx941__) || defined(__gfx940__)
inline constexpr bool kIsCdna3 = true;
#else
inline constexpr bool kIsCdna3 = false;
#endif

#if defined(__gfx950__)
inline constexpr bool kIsCdna4 = true;
#else
inline constexpr bool kIsCdna4 = false;
#endif

#if defined(__GFX11__) || defined(__GFX12__) || defined(__gfx1100__) || defined(__gfx1200__)
inline constexpr bool kIsRdna = true;
#else
inline constexpr bool kIsRdna = false;
#endif

inline constexpr bool kHasNativeFp8   = kIsCdna3 || kIsCdna4;
inline constexpr bool kHasNativeMxfp4 = kIsCdna4;

// Maximum number of wavefronts per block of size BLOCK_SIZE.
template <int BlockSize>
inline constexpr int kWavesPerBlock = (BlockSize + kWarpSize - 1) / kWarpSize;

// Portable device/system memory visibility fences (pure HIP — zero inline ASM).
__device__ __forceinline__ void device_fence() {
    __threadfence();
}

__device__ __forceinline__ void system_fence() {
    __threadfence_system();
}

// Portable spin-loop backoff hint (zero target-specific inline ASM).
__device__ __forceinline__ void spin_pause() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_s_sleep(1);
#endif
}

} // namespace sybila::kernels::core
