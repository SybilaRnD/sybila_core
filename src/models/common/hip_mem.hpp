#pragma once

// ============================================================================
// sybila_core: Shared HIP Allocation, Device-Guard & Bump Arena Carver Helpers
// Zero runtime overhead (header-only inline/templates).
// ============================================================================

#include "sybila/detail/dtype_conv.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>

#include <hip/hip_runtime.h>

namespace sybila::models_common {

template <typename T>
inline void hip_free_ptr(T*& p) noexcept {
    if (p != nullptr) {
        (void)hipFree(p);
        p = nullptr;
    }
}

template <typename T>
inline void hip_host_free_ptr(T*& p) noexcept {
    if (p != nullptr) {
        (void)hipHostFree(p);
        p = nullptr;
    }
}

inline void* gpu_alloc(size_t bytes, bool zero, int rank,
                       const char* model_tag, const char* buf_tag) noexcept {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    const hipError_t err = hipMalloc(&p, bytes);
    if (err != hipSuccess || p == nullptr) {
        std::fprintf(stderr, "[sybila][%s] ERROR: rank %d hipMalloc(%s, %.2f MiB) failed: %s\n",
                     model_tag ? model_tag : "model", rank, buf_tag ? buf_tag : "buf",
                     static_cast<double>(bytes) / (1024.0 * 1024.0),
                     hipGetErrorString(err));
        return nullptr;
    }
    if (zero) (void)hipMemset(p, 0, bytes);
    return p;
}

inline void* gpu_alloc_fg(size_t bytes, bool zero, int rank,
                          const char* model_tag, const char* buf_tag) noexcept {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    hipError_t err = hipExtMallocWithFlags(&p, bytes, hipDeviceMallocFinegrained);
    if (err != hipSuccess) err = hipMalloc(&p, bytes);
    if (err != hipSuccess || p == nullptr) {
        std::fprintf(stderr, "[sybila][%s] ERROR: rank %d alloc_fg(%s, %.2f MiB) failed: %s\n",
                     model_tag ? model_tag : "model", rank, buf_tag ? buf_tag : "buf",
                     static_cast<double>(bytes) / (1024.0 * 1024.0),
                     hipGetErrorString(err));
        return nullptr;
    }
    if (zero) (void)hipMemset(p, 0, bytes);
    return p;
}

// RAII HIP active-device restorer (safe across early returns)
struct HipDeviceGuard {
    int  saved_dev = -1;
    bool active    = false;

    explicit HipDeviceGuard(int dev_id) noexcept {
        if (dev_id >= 0 && hipGetDevice(&saved_dev) == hipSuccess) {
            if (saved_dev != dev_id) {
                if (hipSetDevice(dev_id) == hipSuccess) {
                    active = true;
                }
            }
        }
    }

    ~HipDeviceGuard() noexcept {
        if (active && saved_dev >= 0) {
            (void)hipSetDevice(saved_dev);
        }
    }

    HipDeviceGuard(const HipDeviceGuard&) = delete;
    HipDeviceGuard& operator=(const HipDeviceGuard&) = delete;
};

// Dual-mode Bump Arena Carver:
//   - When `base == nullptr`: dry-run size measurement (fields stay untouched, 0 UB sentinel hacks!)
//   - When `base != nullptr`: carves aligned typed sub-pointers from `base`
// Guarantees 100% single-source-of-truth between `extra_arena_bytes()` and `ensure_arch_scratch()`!
struct BumpArenaCarver {
    uint8_t* base      = nullptr;
    size_t   offset    = 0;
    size_t   alignment = 256;

    explicit BumpArenaCarver(void* base_ptr = nullptr, size_t align_bytes = 256) noexcept
        : base(static_cast<uint8_t*>(base_ptr)), offset(0), alignment(align_bytes) {}

    template <typename T>
    void carve(T*& field, size_t bytes, size_t min_bytes = 256) noexcept {
        offset = align_up(offset, alignment);
        if (base != nullptr) {
            field = reinterpret_cast<T*>(base + offset);
        }
        offset += std::max<size_t>(bytes, min_bytes);
    }

    void reserve(size_t bytes, size_t min_bytes = 256) noexcept {
        offset = align_up(offset, alignment);
        offset += std::max<size_t>(bytes, min_bytes);
    }

    size_t total_bytes() const noexcept {
        return align_up(offset, alignment);
    }
};

} // namespace sybila::models_common
