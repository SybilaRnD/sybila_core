// SPDX-License-Identifier: GPL-3.0-only
// ============================================================================
// sybila_core (gfx90a): Tier-2 Level-3 AMDGCN Wave-C3 Fused DSV4.1 `.hsaco`
//
// Accelerates the two highest-frequency launch & bandwidth bottlenecks in
// DeepSeek-V4.1 decode (`T = 1..16`) on MI250 / MI250X (CDNA2 / gfx90a) using
// 3 hand-assembled COV6 `_kp` AMDGCN microkernels (strict IEEE-754 RNE, FTZ=0,
// plain `-mcpu=gfx90a`, NO `:xnack-`, <= 56 VGPR, <= 4 AGPR, 0 B scratch,
// 0 spills, MI200 ISA Table 26 hazard-safe):
//
//   1. `sybila_dsv41_router_gemm_topk_fused`
//      - `dsv41_c3_router_topk_m8_kp`  (`T = 1..8`,  48 VGPR + 4 AGPR, 6912 B LDS)
//      - `dsv41_c3_router_topk_m16_kp` (`T = 9..16`, 52 VGPR + 4 AGPR, 9216 B LDS)
//      - Single-launch fused Router GEMM (`gate_w [384, 5120]` raw BF16,
//        192 CTAs = 24x8, 2 waves/CTA, double-buffered SADDR `slc` 16x16x16
//        BF16 MFMA, 0 K-loop barriers) + L2-resident `[8, T, 384]` split-K
//        reduce + `done_cnt` last-CTA exact SqrtSoftplus+Bias (text/VL via
//        `vis_map`) + pure-DPP packed-u64 TopK-6 + self-reset `done_cnt`.
//
//   2. `sybila_mhc_prenorm_sinkhorn`
//      - `dsv41_c3_mhc_prenorm_sinkhorn_kp` (`T = 1..16`, `K % 256 == 0`,
//        56 VGPR + 0 AGPR, 1600 B LDS, 2D Grid `(sp, 7, 1)`, Block `256`)
//      - 280 CTAs at `g_sp = 40` (~2.7 CTAs/CU on MI250 vs 40 CTAs in CDNA):
//        1-ahead 128B-coalesced `global_load_dwordx4 ... slc` on `fn_w [24, K]`
//        + 2x-rate `v_pk_fma_f32` across all `T` tokens + 4-wave cooperative
//        RMS `sq` + `done_cnt` last-CTA exact parallel 16-token x 16-lane
//        runtime-`sinkhorn_repeat` Sinkhorn + self-reset `done_cnt`.
//
// Seamlessly falls back to `sybila::kernels::cdna::*` on arbitrary shapes,
// unsupported `T`/alignment/score_mode, non-gfx90a devices, uncached hipGraph
// capture, or `SYBILA_DISABLE_HSACO=1`.
// ============================================================================

#include "kernels/api/kernel_ops.hpp"
#include "kernels/arch/gfx90a/hip/gfx90a_hsaco_cache.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <mutex>

namespace sybila::kernels::gfx90a {

namespace detail {

inline bool is_ptr_aligned_c3(const void* p, uintptr_t align) noexcept {
    return (p != nullptr) && ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
}

inline bool is_ptr_aligned_or_null_c3(const void* p, uintptr_t align) noexcept {
    return (p == nullptr) || ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
}

// ----------------------------------------------------------------------------
// Packed 80 B KernArgs matching `emit_dsv41_fused_c3.py` Router TopK-6 kernels
// ----------------------------------------------------------------------------
struct __attribute__((packed)) Dsv41C3RouterTopkArgs {
    uint64_t x_bf16;        // 0x00: const u16*   [M, 5120] (16B aligned)
    uint64_t gate_w_bf16;   // 0x08: const u16*   [384, 5120] (16B aligned)
    uint64_t partial_f32;   // 0x10: float*       [8, M, 384] (L2-resident scratch)
    uint64_t done_cnt_u32;  // 0x18: uint32_t*    [1] (pre-zeroed, auto-reset to 0)
    int32_t  M;             // 0x20: 1..16
    float    routed_scale;  // 0x24: FP32
    uint64_t bias_text_f32; // 0x28: const float* [384], nullable
    uint64_t bias_vl_f32;   // 0x30: const float* [384], nullable
    uint64_t vis_map;       // 0x38: const i32*   [M], nullable
    uint64_t topk_ids;      // 0x40: int32_t*     [M, 6]
    uint64_t topk_weights;  // 0x48: float*       [M, 6]
};

static_assert(sizeof(Dsv41C3RouterTopkArgs) == 80u, "Dsv41C3RouterTopkArgs must be 80 bytes");
static_assert(offsetof(Dsv41C3RouterTopkArgs, x_bf16)        == 0x00u, "x_bf16 offset mismatch");
static_assert(offsetof(Dsv41C3RouterTopkArgs, gate_w_bf16)   == 0x08u, "gate_w_bf16 offset mismatch");
static_assert(offsetof(Dsv41C3RouterTopkArgs, partial_f32)   == 0x10u, "partial_f32 offset mismatch");
static_assert(offsetof(Dsv41C3RouterTopkArgs, done_cnt_u32)  == 0x18u, "done_cnt_u32 offset mismatch");
static_assert(offsetof(Dsv41C3RouterTopkArgs, M)             == 0x20u, "M offset mismatch");
static_assert(offsetof(Dsv41C3RouterTopkArgs, routed_scale)  == 0x24u, "routed_scale offset mismatch");
static_assert(offsetof(Dsv41C3RouterTopkArgs, bias_text_f32) == 0x28u, "bias_text_f32 offset mismatch");
static_assert(offsetof(Dsv41C3RouterTopkArgs, bias_vl_f32)   == 0x30u, "bias_vl_f32 offset mismatch");
static_assert(offsetof(Dsv41C3RouterTopkArgs, vis_map)       == 0x38u, "vis_map offset mismatch");
static_assert(offsetof(Dsv41C3RouterTopkArgs, topk_ids)      == 0x40u, "topk_ids offset mismatch");
static_assert(offsetof(Dsv41C3RouterTopkArgs, topk_weights)  == 0x48u, "topk_weights offset mismatch");

// ----------------------------------------------------------------------------
// Packed 120 B KernArgs matching `emit_dsv41_fused_c3.py` mHC Prenorm+Sinkhorn
// ----------------------------------------------------------------------------
struct __attribute__((packed)) Dsv41C3MhcPrenormArgs {
    uint64_t x_4h_bf16;       // 0x00: const u16*   [T, K] (8B aligned)
    uint64_t fn_w_f32;        // 0x08: const float* [24, K] (16B aligned)
    uint64_t partial_f32;     // 0x10: float*       [g_sp, T, 25]
    uint64_t done_cnt;        // 0x18: uint32_t*    [1] (pre-zeroed, auto-reset to 0)
    int32_t  T;               // 0x20: 1..16
    int32_t  K;               // 0x24: K % 256 == 0, >= 256
    int32_t  g_sp;            // 0x28: 1 <= g_sp <= K/256
    int32_t  chunks_q;        // 0x2C: (K/256) / g_sp
    int32_t  chunks_r;        // 0x30: (K/256) % g_sp
    int32_t  sinkhorn_repeat; // 0x34: >= 1
    uint64_t hc_scale_f32;    // 0x38: const float* [3]
    uint64_t hc_base_f32;     // 0x40: const float* [24]
    uint64_t pre_out;         // 0x48: float*       [T, 4]
    uint64_t post_out;        // 0x50: float*       [T, 4]
    uint64_t comb_out;        // 0x58: float*       [T, 16]
    float    inv_rms_numel;   // 0x60: 1.0f / float(K)
    float    safe_rms_eps;    // 0x64: fmaxf(rms_eps, 1e-12f)
    float    hc_pre_eps;      // 0x68
    float    safe_sh_eps;     // 0x6C: fmaxf(hc_sinkhorn_eps, 1e-12f)
    float    hc_post_mult;    // 0x70
    uint32_t _pad = 0u;       // 0x74
};

static_assert(sizeof(Dsv41C3MhcPrenormArgs) == 120u, "Dsv41C3MhcPrenormArgs must be 120 bytes");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, x_4h_bf16)       == 0x00u, "x_4h_bf16 offset mismatch");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, fn_w_f32)        == 0x08u, "fn_w_f32 offset mismatch");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, partial_f32)     == 0x10u, "partial_f32 offset mismatch");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, done_cnt)        == 0x18u, "done_cnt offset mismatch");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, T)               == 0x20u, "T offset mismatch");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, K)               == 0x24u, "K offset mismatch");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, g_sp)            == 0x28u, "g_sp offset mismatch");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, chunks_q)        == 0x2Cu, "chunks_q offset mismatch");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, chunks_r)        == 0x30u, "chunks_r offset mismatch");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, sinkhorn_repeat) == 0x34u, "sinkhorn_repeat offset mismatch");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, hc_scale_f32)    == 0x38u, "hc_scale_f32 offset mismatch");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, hc_base_f32)     == 0x40u, "hc_base_f32 offset mismatch");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, pre_out)         == 0x48u, "pre_out offset mismatch");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, post_out)        == 0x50u, "post_out offset mismatch");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, comb_out)        == 0x58u, "comb_out offset mismatch");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, inv_rms_numel)   == 0x60u, "inv_rms_numel offset mismatch");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, safe_rms_eps)    == 0x64u, "safe_rms_eps offset mismatch");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, hc_pre_eps)      == 0x68u, "hc_pre_eps offset mismatch");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, safe_sh_eps)     == 0x6Cu, "safe_sh_eps offset mismatch");
static_assert(offsetof(Dsv41C3MhcPrenormArgs, hc_post_mult)    == 0x70u, "hc_post_mult offset mismatch");

inline constexpr const char* kRouterTopkStems[2] = {
    "dsv41_c3_router_topk_m8_kp",
    "dsv41_c3_router_topk_m16_kp",
};

inline HsacoDeviceSlot& router_topk_slot(int m_idx) noexcept {
    static HsacoDeviceSlot s_slots[2];
    return s_slots[m_idx];
}

inline HsacoDeviceSlot& mhc_prenorm_slot() noexcept {
    static HsacoDeviceSlot s_slot;
    return s_slot;
}

// Per-device L2-resident split-K staging buffer for 192-CTA router:
//   [0, 196608):       float    partial_f32[8 * 16 * 384]  (192 KiB, write-before-read)
//   [196608, 196612):  uint32_t done_cnt_u32[1]            (4 B, zeroed once; kernel auto-resets)
// Immortal per-device allocation (matches `get_cached_mxfp4_bf16x2_lut` in gfx90a_hsaco_cache.hpp):
//   - Zero hipMalloc / zero mutex on hot path (~1 ns atomic load)
//   - Never allocates during active hipGraph capture (falls back cleanly if uncached)
//   - Never calls hipFree during static teardown
inline constexpr size_t kRouterPartialBytes = 8u * 16u * 384u * sizeof(float); // 196608 B (4 KiB aligned)
inline constexpr size_t kRouterScratchBytes = kRouterPartialBytes + 256u;

inline uint8_t* get_cached_router_scratch(int dev, hipStream_t stream) noexcept {
    if (dev < 0 || dev >= 64) return nullptr;
    static std::atomic<uintptr_t> s_buf[64];
    const uintptr_t cached = s_buf[dev].load(std::memory_order_acquire);
    if (cached > 1u) return reinterpret_cast<uint8_t*>(cached);
    if (cached == 1u) return nullptr;

    if (stream != nullptr) {
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(stream, &cap) == hipSuccess && cap != hipStreamCaptureStatusNone) {
            return nullptr;
        }
    }

    auto& st = device_state(dev);
    std::lock_guard<std::mutex> lk(st.mu);
    const uintptr_t cur = s_buf[dev].load(std::memory_order_acquire);
    if (cur > 1u) return reinterpret_cast<uint8_t*>(cur);
    if (cur == 1u) return nullptr;

    uint8_t* d_buf = nullptr;
    if (hipMalloc(&d_buf, kRouterScratchBytes) != hipSuccess || d_buf == nullptr) {
        (void)hipGetLastError();
        s_buf[dev].store(1u, std::memory_order_release);
        return nullptr;
    }
    const uint32_t zero_u32 = 0u;
    if (hipMemcpy(d_buf + kRouterPartialBytes, &zero_u32, sizeof(zero_u32),
                  hipMemcpyHostToDevice) != hipSuccess) {
        (void)hipFree(d_buf);
        (void)hipGetLastError();
        s_buf[dev].store(1u, std::memory_order_release);
        return nullptr;
    }
    s_buf[dev].store(reinterpret_cast<uintptr_t>(d_buf), std::memory_order_release);
    return d_buf;
}

} // namespace detail

// ============================================================================
// Public Tier-2 gfx90a Entry Points (2 ops)
// ============================================================================

// Fallback 192-CTA HIP fastpath in dsv41_ep_dedup.hip (handles T<=4 for
// NORM_SIGMOID_BIAS, non-6 topk, and SYBILA_DISABLE_HSACO=1, then forwards to cdna).
void sybila_dsv41_router_gemm_topk_fused_hip_192cta(
    const void*    x_bf16,
    const void*    gate_w_bf16,
    const float*   bias_text_f32,
    const float*   bias_vl_f32,
    const int32_t* vis_map,
    float*         logits_scratch_f32,
    uint32_t*      done_cnt_u32,
    int32_t*       topk_ids,
    float*         topk_weights,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        num_experts,
    int32_t        topk,
    int32_t        score_mode,
    float          routed_scale,
    hipStream_t    stream
);

void sybila_dsv41_router_gemm_topk_fused(
    const void*    x_bf16,
    const void*    gate_w_bf16,
    const float*   bias_text_f32,
    const float*   bias_vl_f32,
    const int32_t* vis_map,
    float*         logits_scratch_f32,
    uint32_t*      done_cnt_u32,
    int32_t*       topk_ids,
    float*         topk_weights,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        num_experts,
    int32_t        topk,
    int32_t        score_mode,
    float          routed_scale,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || num_experts <= 0 || topk <= 0 ||
        x_bf16 == nullptr || gate_w_bf16 == nullptr ||
        topk_ids == nullptr || topk_weights == nullptr) {
        return;
    }

    const bool fast_ok =
        (num_tokens >= 1 && num_tokens <= 16) &&
        (hidden_size == 5120) &&
        (num_experts == 384) &&
        (topk == 6) &&
        (score_mode == SYBILA_ROUTER_SQRTSOFTPLUS_BIAS) &&
        detail::is_ptr_aligned_c3(x_bf16, 16u) &&
        detail::is_ptr_aligned_c3(gate_w_bf16, 16u) &&
        detail::is_ptr_aligned_c3(topk_ids, 4u) &&
        detail::is_ptr_aligned_c3(topk_weights, 4u) &&
        detail::is_ptr_aligned_or_null_c3(bias_text_f32, 4u) &&
        detail::is_ptr_aligned_or_null_c3(bias_vl_f32, 4u) &&
        detail::is_ptr_aligned_or_null_c3(vis_map, 4u) &&
        detail::is_ptr_aligned_or_null_c3(done_cnt_u32, 4u);

    if (fast_ok) {
        const int m_idx = (num_tokens <= 8) ? 0 : 1;
        int dev = -1;
        hipFunction_t fn = get_cached_hsaco_fn(
            detail::router_topk_slot(m_idx),
            detail::kRouterTopkStems[m_idx],
            stream,
            &dev);

        if (fn != nullptr && dev >= 0) {
            uint8_t* scratch = detail::get_cached_router_scratch(dev, stream);
            if (scratch != nullptr) {
                uint32_t* active_done = (done_cnt_u32 != nullptr)
                    ? done_cnt_u32
                    : reinterpret_cast<uint32_t*>(scratch + detail::kRouterPartialBytes);

                detail::Dsv41C3RouterTopkArgs args{};
                args.x_bf16        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(x_bf16));
                args.gate_w_bf16   = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(gate_w_bf16));
                args.partial_f32   = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(scratch));
                args.done_cnt_u32  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(active_done));
                args.M             = num_tokens;
                args.routed_scale  = routed_scale;
                args.bias_text_f32 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(bias_text_f32));
                args.bias_vl_f32   = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(bias_vl_f32));
                args.vis_map       = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vis_map));
                args.topk_ids      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(topk_ids));
                args.topk_weights  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(topk_weights));

                if (sybila::hsaco::HsacoRegistry::launch(
                        fn, 24u, 8u, 1u, 128u, 1u, 1u, 0u, stream, args) == hipSuccess) {
                    return;
                }
                (void)hipGetLastError();
            }
        }
    }

    sybila_dsv41_router_gemm_topk_fused_hip_192cta(
        x_bf16, gate_w_bf16, bias_text_f32, bias_vl_f32, vis_map,
        logits_scratch_f32, done_cnt_u32, topk_ids, topk_weights,
        num_tokens, hidden_size, num_experts, topk, score_mode, routed_scale, stream);
}

void sybila_mhc_prenorm_sinkhorn(
    const void*  x_4h_bf16,
    const float* fn_w_f32,
    const float* hc_scale_f32,
    const float* hc_base_f32,
    float*       partial_f32,
    uint32_t*    done_cnt,
    float*       pre_out,
    float*       post_out,
    float*       comb_out,
    int32_t      num_tokens,
    int32_t      k_dim,
    int32_t      g_sp,
    float        rms_eps,
    float        hc_pre_eps,
    float        hc_sinkhorn_eps,
    float        hc_post_mult,
    int32_t      sinkhorn_repeat,
    hipStream_t  stream
) {
    if (num_tokens <= 0 || k_dim <= 0) return;

    const bool fast_ok =
        (num_tokens >= 1 && num_tokens <= 16) &&
        (k_dim >= 256 && (k_dim & 255) == 0) &&
        detail::is_ptr_aligned_c3(x_4h_bf16, 8u) &&
        detail::is_ptr_aligned_c3(fn_w_f32, 16u) &&
        detail::is_ptr_aligned_c3(hc_scale_f32, 4u) &&
        detail::is_ptr_aligned_c3(hc_base_f32, 4u) &&
        detail::is_ptr_aligned_c3(partial_f32, 4u) &&
        detail::is_ptr_aligned_c3(done_cnt, 4u) &&
        detail::is_ptr_aligned_c3(pre_out, 4u) &&
        detail::is_ptr_aligned_c3(post_out, 4u) &&
        detail::is_ptr_aligned_c3(comb_out, 4u);

    if (fast_ok) {
        hipFunction_t fn = get_cached_hsaco_fn(
            detail::mhc_prenorm_slot(),
            "dsv41_c3_mhc_prenorm_sinkhorn_kp",
            stream);

        if (fn != nullptr) {
            const int32_t n_chunks = k_dim >> 8; // k_dim / 256 (>= 1)
            int32_t sp = (g_sp > 0) ? g_sp : 20;
            if (sp > n_chunks) sp = n_chunks;
            if (sp < 1) sp = 1;

            const int32_t chunks_q = n_chunks / sp;
            const int32_t chunks_r = n_chunks % sp;
            const int32_t sr       = (sinkhorn_repeat > 0) ? sinkhorn_repeat : 1;

            detail::Dsv41C3MhcPrenormArgs args{};
            args.x_4h_bf16       = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(x_4h_bf16));
            args.fn_w_f32        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(fn_w_f32));
            args.partial_f32     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(partial_f32));
            args.done_cnt        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(done_cnt));
            args.T               = num_tokens;
            args.K               = k_dim;
            args.g_sp            = sp;
            args.chunks_q        = chunks_q;
            args.chunks_r        = chunks_r;
            args.sinkhorn_repeat = sr;
            args.hc_scale_f32    = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(hc_scale_f32));
            args.hc_base_f32     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(hc_base_f32));
            args.pre_out         = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(pre_out));
            args.post_out        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(post_out));
            args.comb_out        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(comb_out));
            args.inv_rms_numel   = 1.0f / static_cast<float>(k_dim);
            args.safe_rms_eps    = std::fmax(rms_eps, 1.0e-12f);
            args.hc_pre_eps      = hc_pre_eps;
            args.safe_sh_eps     = std::fmax(hc_sinkhorn_eps, 1.0e-12f);
            args.hc_post_mult    = hc_post_mult;
            args._pad            = 0u;

            if (sybila::hsaco::HsacoRegistry::launch(
                    fn, static_cast<uint32_t>(sp), 7u, 1u, 256u, 1u, 1u, 0u, stream, args) == hipSuccess) {
                return;
            }
            (void)hipGetLastError();
        }
    }

    cdna::sybila_mhc_prenorm_sinkhorn(
        x_4h_bf16, fn_w_f32, hc_scale_f32, hc_base_f32,
        partial_f32, done_cnt, pre_out, post_out, comb_out,
        num_tokens, k_dim, g_sp, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
        hc_post_mult, sinkhorn_repeat, stream);
}

void warmup_gfx90a_tier2_hsacos_current_device() noexcept {
    const int dev = detail::current_hip_device_fast();
    if (dev < 0) return;
    detail::preload_tier2_hsacos_on_device(dev);
    (void)get_cached_mxfp4_bf16x2_lut(dev, nullptr);
    (void)detail::get_cached_router_scratch(dev, nullptr);
}

} // namespace sybila::kernels::gfx90a
