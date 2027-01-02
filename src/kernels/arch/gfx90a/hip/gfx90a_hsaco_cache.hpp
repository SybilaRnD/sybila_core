#pragma once

// ============================================================================
// Per-Device Lock-Free Lazy HSACO Function & MXFP4 LUT Cache for Tier-2 gfx90a
// - Zero mutex locks / zero allocations / zero hash lookups on hot path (~2 ns)
// - 100% multi-GPU safe (independent hipModule_t & LUT per device 0..63)
// - 100% hipGraph capture safe (never calls hipMalloc/hipModuleLoad if preloaded
//   or lazily initialized before capture; honours SYBILA_DISABLE_HSACO=1 for A/B)
// - Immortal heap singletons (never calls hipModuleUnload during static dtor!)
// ============================================================================

#include "kernels/runtime/hsaco_loader.hpp"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <mutex>
#include <string>

namespace sybila::kernels::gfx90a {

struct HsacoDeviceSlot {
    std::atomic<uintptr_t> fn[64]; // 0 = uninit, 1 = unavailable, else hipFunction_t
    HsacoDeviceSlot() noexcept {
        for (auto& a : fn) a.store(0u, std::memory_order_relaxed);
    }
};

namespace detail {

inline bool hsaco_env_disabled() noexcept {
    static const bool disabled = []() noexcept {
        const char* v = std::getenv("SYBILA_DISABLE_HSACO");
        return (v != nullptr && v[0] != '\0' && v[0] != '0');
    }();
    return disabled;
}

inline int current_hip_device_fast() noexcept {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) {
        (void)hipGetLastError();
        return -1;
    }
    return dev;
}

inline bool is_gfx90a_device(int dev) noexcept {
    static std::atomic<int8_t> s_is_90a[64]; // 0 = uninit, 1 = yes, -1 = no
    int8_t cached = s_is_90a[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached > 0;
    hipDeviceProp_t prop{};
    bool ok = false;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
        const std::string arch(prop.gcnArchName);
        ok = (arch.rfind("gfx90a", 0) == 0);
    } else {
        (void)hipGetLastError();
    }
    s_is_90a[dev].store(ok ? int8_t{1} : int8_t{-1}, std::memory_order_release);
    return ok;
}

struct PerDeviceHsacoState {
    std::mutex                   mu;
    sybila::hsaco::HsacoRegistry reg;
    std::string                  dir;
    bool                         dir_probed = false;
    uint32_t*                    mxfp4_lut  = nullptr;
};

inline PerDeviceHsacoState& device_state(int dev) {
    // Immortal heap array: intentionally never destroyed after ROCr teardown.
    static PerDeviceHsacoState* const s_states = new PerDeviceHsacoState[64];
    return s_states[dev];
}

inline hipFunction_t load_hsaco_slow(int dev, HsacoDeviceSlot& slot, const char* stem, hipStream_t stream) noexcept {
    if (hsaco_env_disabled() || !is_gfx90a_device(dev)) {
        slot.fn[dev].store(1u, std::memory_order_release);
        return nullptr;
    }

    auto& st = device_state(dev);
    std::lock_guard<std::mutex> lk(st.mu);
    const uintptr_t cur = slot.fn[dev].load(std::memory_order_acquire);
    if (cur > 1u) return reinterpret_cast<hipFunction_t>(cur);
    if (cur == 1u) return nullptr;

    // Fast-path: if already preloaded in `st.reg` (e.g. via GpuContext warmup),
    // bind directly into the lock-free slot — 100% hipGraph capture safe!
    if (hipFunction_t pre = st.reg.get(stem)) {
        slot.fn[dev].store(reinterpret_cast<uintptr_t>(pre), std::memory_order_release);
        return pre;
    }

    // Never trigger hipModuleLoad from disk while actively capturing a HIP graph.
    if (stream != nullptr) {
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(stream, &cap) == hipSuccess && cap != hipStreamCaptureStatusNone) {
            return nullptr;
        }
    }

    if (!st.dir_probed) {
        st.dir = sybila::hsaco::resolve_hsaco_dir("gfx90a");
        st.dir_probed = true;
    }
    if (st.dir.empty()) {
        slot.fn[dev].store(1u, std::memory_order_release);
        return nullptr;
    }
    if (!st.reg.load_one(st.dir, stem)) {
        slot.fn[dev].store(1u, std::memory_order_release);
        return nullptr;
    }
    hipFunction_t f = st.reg.get(stem);
    slot.fn[dev].store(f ? reinterpret_cast<uintptr_t>(f) : 1u, std::memory_order_release);
    return f;
}

inline void preload_tier2_hsacos_on_device(int dev) noexcept {
    if (dev < 0 || dev >= 64 || hsaco_env_disabled() || !is_gfx90a_device(dev)) return;
    static std::atomic<uint8_t> s_preloaded[64];
    if (s_preloaded[dev].load(std::memory_order_acquire) != 0) return;

    auto& st = device_state(dev);
    std::lock_guard<std::mutex> lk(st.mu);
    if (s_preloaded[dev].load(std::memory_order_acquire) != 0) return;
    if (!st.dir_probed) {
        st.dir = sybila::hsaco::resolve_hsaco_dir("gfx90a");
        st.dir_probed = true;
    }
    if (!st.dir.empty()) {
        static constexpr const char* kTier2Stems[] = {
            "bf16_dyn_m8_wk1_b_kp",  "bf16_dyn_m8_wk2_b_kp",  "bf16_dyn_m8_wk4_b_kp",
            "bf16_dyn_m8_wk1_f_kp",  "bf16_dyn_m8_wk2_f_kp",  "bf16_dyn_m8_wk4_f_kp",
            "bf16_dyn_m16_wk1_b_kp", "bf16_dyn_m16_wk2_b_kp", "bf16_dyn_m16_wk4_b_kp",
            "bf16_dyn_m16_wk1_f_kp", "bf16_dyn_m16_wk2_f_kp", "bf16_dyn_m16_wk4_f_kp",
            "q4_moe_fp8_g1_swiglu_h2048_kp", "q4_moe_fp8_g2_reduce_h2048_kp",
            "nc_moe_mxfp4_w1_relu2_k768_kp", "nc_moe_mxfp4_w2_reduce_n768_kp",
            "dsv41_c3_router_topk_m8_kp", "dsv41_c3_router_topk_m16_kp",
            "dsv41_c3_mhc_prenorm_sinkhorn_kp",
            "q4nc_c3_lm_head_bf16_h2048_m1_kp", "q4nc_c3_lm_head_bf16_h2048_m4_kp",
            "q4nc_c3_lm_head_mxfp8_m1_kp",      "q4nc_c3_lm_head_mxfp8_m4_kp",
            "q4nc_c3_hc_mix_down_inj_kp",       "q4nc_c3_hc_mix_up_reduce_kp",
            "dsv41_c4_mla_idx_logits_t1_kp",    "dsv41_c4_mla_mask_cand_kp",
        };
        for (const char* stem : kTier2Stems) {
            (void)st.reg.load_one(st.dir, stem);
        }
    }
    s_preloaded[dev].store(1u, std::memory_order_release);
}

} // namespace detail

inline hipFunction_t get_cached_hsaco_fn(
    HsacoDeviceSlot& slot, const char* stem, hipStream_t stream = nullptr, int* out_dev = nullptr
) noexcept {
    if (detail::hsaco_env_disabled()) return nullptr;
    const int dev = detail::current_hip_device_fast();
    if (dev < 0) return nullptr;
    if (out_dev) *out_dev = dev;
    const uintptr_t v = slot.fn[dev].load(std::memory_order_acquire);
    if (v > 1u) return reinterpret_cast<hipFunction_t>(v);
    if (v == 1u) return nullptr;
    return detail::load_hsaco_slow(dev, slot, stem, stream);
}

// 256-entry OCP MXFP4 (2x E2M1 nibbles -> packed BF16x2 uint32) LUT on device `dev`.
// Index `b` = (hi_nib << 4) | lo_nib; low 16b = BF16(lo_nib), high 16b = BF16(hi_nib).
inline const uint32_t* get_cached_mxfp4_bf16x2_lut(int dev, hipStream_t stream = nullptr) noexcept {
    if (dev < 0 || dev >= 64) return nullptr;
    static std::atomic<uintptr_t> s_lut[64];
    const uintptr_t v = s_lut[dev].load(std::memory_order_acquire);
    if (v > 1u) return reinterpret_cast<const uint32_t*>(v);
    if (v == 1u) return nullptr;
    if (stream != nullptr) {
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(stream, &cap) == hipSuccess && cap != hipStreamCaptureStatusNone) {
            return nullptr;
        }
    }

    auto& st = detail::device_state(dev);
    std::lock_guard<std::mutex> lk(st.mu);
    const uintptr_t cur = s_lut[dev].load(std::memory_order_acquire);
    if (cur > 1u) return reinterpret_cast<const uint32_t*>(cur);
    if (cur == 1u) return nullptr;

    static constexpr uint16_t kE2m1Bf16[16] = {
        0x0000u, 0x3F00u, 0x3F80u, 0x3FC0u, 0x4000u, 0x4040u, 0x4080u, 0x40C0u,
        0x8000u, 0xBF00u, 0xBF80u, 0xBFC0u, 0xC000u, 0xC040u, 0xC080u, 0xC0C0u
    };
    uint32_t h_lut[256];
    for (int b = 0; b < 256; ++b) {
        const uint16_t lo = kE2m1Bf16[b & 0xF];
        const uint16_t hi = kE2m1Bf16[(b >> 4) & 0xF];
        h_lut[b] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
    uint32_t* d_lut = nullptr;
    if (hipMalloc(&d_lut, sizeof(h_lut)) != hipSuccess || d_lut == nullptr) {
        (void)hipGetLastError();
        s_lut[dev].store(1u, std::memory_order_release);
        return nullptr;
    }
    if (hipMemcpy(d_lut, h_lut, sizeof(h_lut), hipMemcpyHostToDevice) != hipSuccess) {
        (void)hipFree(d_lut);
        (void)hipGetLastError();
        s_lut[dev].store(1u, std::memory_order_release);
        return nullptr;
    }
    st.mxfp4_lut = d_lut;
    s_lut[dev].store(reinterpret_cast<uintptr_t>(d_lut), std::memory_order_release);
    return d_lut;
}

} // namespace sybila::kernels::gfx90a
