#pragma once

// ============================================================================
// sybila_core: Compile-Time GPU Architecture Traits (Multi-Rack HIP Core)
// Supports CDNA1 (gfx908), CDNA2 (gfx90a), CDNA3 (gfx942), CDNA4 (gfx950),
// future CDNA5+ (gfx9xx), and RDNA3/4 (gfx11/12).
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

#if defined(__gfx908__)
inline constexpr bool kIsCdna1 = true;
#else
inline constexpr bool kIsCdna1 = false;
#endif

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

inline constexpr bool kIsCdna         = kIsCdna1 || kIsCdna2 || kIsCdna3 || kIsCdna4;
inline constexpr bool kHasMfmaBf16_1k = kIsCdna2 || kIsCdna3 || kIsCdna4;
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

// CDNA cross-generation cache-coherency helpers:
//   - On gfx90a (CDNA2): emits exact battle-tested inline ASM (0-cycle regression!)
//   - On gfx942 (CDNA3), gfx950 (CDNA4), and future CDNA5+: uses portable HIP
//     fences so LLVM emits native target cache-control (buffer_inv sc0 sc1 / etc.).
__device__ __forceinline__ void cdna_inv_l1() {
#if defined(__gfx90a__)
    asm volatile("buffer_wbinvl1_vol" ::: "memory");
#else
    __threadfence();
#endif
}

__device__ __forceinline__ void cdna_inv_l1_scalar() {
#if defined(__gfx90a__)
    asm volatile("buffer_wbinvl1_vol\n\ts_dcache_inv\n\ts_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
#else
    __threadfence();
#endif
}

__device__ __forceinline__ void cdna_inv_l2_l1() {
#if defined(__gfx90a__)
    asm volatile("buffer_invl2\n\tbuffer_wbinvl1_vol\n\ts_waitcnt vmcnt(0)" ::: "memory");
#else
    __threadfence_system();
#endif
}

// Portable spin-loop backoff hint (zero target-specific inline ASM).
__device__ __forceinline__ void spin_pause() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_s_sleep(1);
#endif
}

} // namespace sybila::kernels::core
