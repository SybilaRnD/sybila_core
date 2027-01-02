// SPDX-License-Identifier: MIT
// ============================================================================
// sybila_core: DeepSeek-V4.1 Full-Width EP=8 & Deduplicated Decode MoE Helpers
//
// Shared plain-C++20 descriptors, constants, and scratch-buffer sizing formulas
// for the Sprint B DSV4.1 micro-optimization kernels:
//   1. sybila_dsv41_router_gemm_topk_fused  (Single-launch BF16 GEMM + bias/VL + TopK)
//   2. sybila_moe_dedup_plan_decode         (Single-CTA EP/non-EP unique expert grouping)
//   3. sybila_moe_mxfp4_dedup_w1_swiglu     (Weight-once multi-token MXFP4 W13 + SwiGLU)
//   4. sybila_moe_mxfp4_dedup_w2_reduce     (Weight-once multi-token MXFP4 W2 + FP32 reduce)
//
// Pure C++20 header (zero HIP/GPU dependency; safe for CPU-only TUs and tests).
// ============================================================================

#pragma once

#include "sybila/detail/dtype_conv.hpp"

#include <cstddef>
#include <cstdint>

namespace sybila {

// ----------------------------------------------------------------------------
// DeepSeek-V4.1 Canonical MoE Constants & Kernel Tile Geometries
// ----------------------------------------------------------------------------

inline constexpr int32_t kDsv41HiddenSize          = 5120;
inline constexpr int32_t kDsv41NumExperts          = 384;
inline constexpr int32_t kDsv41TopK                = 6;
inline constexpr int32_t kDsv41DraftExperts        = 128;
inline constexpr int32_t kDsv41DraftTopK           = 3;
inline constexpr int32_t kDsv41InterFull           = 2304; // Full EP=8 (72 MXFP4 blocks)
inline constexpr int32_t kDsv41InterTp8            = 288;  // TP=8 slice (9 MXFP4 blocks)
inline constexpr float   kDsv41SwigluLimit         = 10.0f;
inline constexpr float   kDsv41RoutedScale         = 1.5f;

// Decode deduplication & fused-router fast-path parameters
inline constexpr int32_t kDsv41DedupMaxDecodeTokens = 16;
inline constexpr int32_t kDsv41DedupW1TileN         = 8;    // CDNA/gfx90a vdot2 rows/CTA (32 lanes/row)
inline constexpr int32_t kDsv41DedupW1MfmaTileN     = 64;   // gfx90a MFMA16 rows/CTA (4 waves x 16)
inline constexpr int32_t kDsv41DedupW2TileN         = 32;   // CDNA/gfx90a vdot2 rows/CTA (8 lanes/row)
inline constexpr int32_t kDsv41DedupW2MfmaTileN     = 128;  // gfx90a MFMA16 rows/CTA (4 waves x 2x16)
inline constexpr int32_t kDsv41DedupMaxTileM        = 16;   // Max tokens processed in a single weight pass
inline constexpr size_t  kDsv41DedupScratchAlign    = 256;  // Cacheline/HBM2e alignment for sub-buffers

// ----------------------------------------------------------------------------
// Pre-Allocated Device Scratch Descriptor (100% hipGraph-Capturable)
//
// All pointer fields are carved from a single contiguous device allocation
// sized by `dsv41_dedup_scratch_bytes(max_tokens, topk, num_experts)`.
// `router_done_cnt` MUST be zero-initialized once at allocation time; the
// fused router kernel auto-resets it to 0 after each execution.
// ----------------------------------------------------------------------------
struct Dsv41DedupPlanDesc {
    int32_t   max_tokens          = 0;
    int32_t   topk                = 0;
    int32_t   num_experts         = 0; // Local EP expert count (or full E for non-EP)
    int32_t   router_experts      = 0; // Full router E (e.g. 384 or 128)
    int32_t   max_unique_exps     = 0; // min(max_tokens * topk, num_experts)

    int32_t*  unique_exp_ids      = nullptr; // [max_unique_exps] local expert IDs, padded -1
    int32_t*  unique_exp_offs     = nullptr; // [max_unique_exps] start offset in sorted_slots
    int32_t*  unique_exp_cnts     = nullptr; // [max_unique_exps] slot count per unique expert
    int32_t*  sorted_slots        = nullptr; // [max_tokens * topk] active original slot indices
    int32_t*  num_unique_exps_dev = nullptr; // [1] active unique expert count on device
    float*    router_logits_f32   = nullptr; // [max_tokens * router_experts] fused router staging
    uint32_t* router_done_cnt     = nullptr; // [1] pre-zeroed self-resetting atomic counter

    size_t    total_bytes         = 0;
};

// ----------------------------------------------------------------------------
// Alignment & Scratch-Buffer Sizing Helpers
// ----------------------------------------------------------------------------

inline constexpr size_t dsv41_dedup_align_up(size_t n, size_t a = kDsv41DedupScratchAlign) noexcept {
    return (a == 0) ? n : ::sybila::align_up(n, a);
}

// Maximum possible number of active unique local experts for a decode batch.
inline constexpr int32_t dsv41_dedup_max_unique(
    int32_t max_tokens, int32_t topk, int32_t num_experts
) noexcept {
    if (max_tokens <= 0 || topk <= 0 || num_experts <= 0) return 0;
    const int64_t slots = static_cast<int64_t>(max_tokens) * static_cast<int64_t>(topk);
    const int64_t cap   = static_cast<int64_t>(num_experts);
    return static_cast<int32_t>((slots < cap) ? slots : cap);
}

// Total device scratch bytes required for both `sybila_moe_dedup_plan_decode`
// and `sybila_dsv41_router_gemm_topk_fused`.
// Pass `num_experts = E` (full model experts, e.g. 384) to size one unified
// buffer usable across both EP=1 and EP=N without re-allocation.
inline constexpr size_t dsv41_dedup_scratch_bytes(
    int32_t max_tokens, int32_t topk, int32_t num_experts
) noexcept {
    if (max_tokens <= 0 || topk <= 0 || num_experts <= 0) return 0;
    const size_t total_slots = static_cast<size_t>(max_tokens) * static_cast<size_t>(topk);
    const size_t max_unique  = static_cast<size_t>(dsv41_dedup_max_unique(max_tokens, topk, num_experts));
    const size_t router_elems = static_cast<size_t>(max_tokens) * static_cast<size_t>(num_experts);

    size_t off = 0;
    off = dsv41_dedup_align_up(off + max_unique * sizeof(int32_t));   // unique_exp_ids
    off = dsv41_dedup_align_up(off + max_unique * sizeof(int32_t));   // unique_exp_offs
    off = dsv41_dedup_align_up(off + max_unique * sizeof(int32_t));   // unique_exp_cnts
    off = dsv41_dedup_align_up(off + total_slots * sizeof(int32_t));  // sorted_slots
    off = dsv41_dedup_align_up(off + 16u * sizeof(int32_t));          // num_unique_exps_dev
    off = dsv41_dedup_align_up(off + router_elems * sizeof(float));   // router_logits_f32
    off = dsv41_dedup_align_up(off + 16u * sizeof(uint32_t));         // router_done_cnt
    return off;
}

// Carve a `Dsv41DedupPlanDesc` view from a contiguous device buffer `base`
// (pass `base = nullptr` to query exact layout size).
// `router_experts == 0` defaults to `num_experts`.
inline Dsv41DedupPlanDesc dsv41_dedup_bind_scratch(
    void*   base,
    int32_t max_tokens,
    int32_t topk,
    int32_t num_experts,
    int32_t router_experts = 0
) noexcept {
    Dsv41DedupPlanDesc d{};
    if (max_tokens <= 0 || topk <= 0 || num_experts <= 0) return d;

    const int32_t r_exp = (router_experts > 0) ? router_experts : num_experts;
    d.max_tokens      = max_tokens;
    d.topk            = topk;
    d.num_experts     = num_experts;
    d.router_experts  = r_exp;
    d.max_unique_exps = dsv41_dedup_max_unique(max_tokens, topk, num_experts);

    const size_t total_slots  = static_cast<size_t>(max_tokens) * static_cast<size_t>(topk);
    const size_t max_unique   = static_cast<size_t>(d.max_unique_exps);
    const size_t router_elems = static_cast<size_t>(max_tokens) * static_cast<size_t>(r_exp);

    auto* ptr = static_cast<uint8_t*>(base);
    size_t off = 0;
    auto carve = [&](size_t bytes) -> void* {
        const size_t cur = dsv41_dedup_align_up(off);
        off = dsv41_dedup_align_up(cur + bytes);
        return ptr ? static_cast<void*>(ptr + cur) : nullptr;
    };

    d.unique_exp_ids      = static_cast<int32_t*>(carve(max_unique * sizeof(int32_t)));
    d.unique_exp_offs     = static_cast<int32_t*>(carve(max_unique * sizeof(int32_t)));
    d.unique_exp_cnts     = static_cast<int32_t*>(carve(max_unique * sizeof(int32_t)));
    d.sorted_slots        = static_cast<int32_t*>(carve(total_slots * sizeof(int32_t)));
    d.num_unique_exps_dev = static_cast<int32_t*>(carve(16u * sizeof(int32_t)));
    d.router_logits_f32   = static_cast<float*>(carve(router_elems * sizeof(float)));
    d.router_done_cnt     = static_cast<uint32_t*>(carve(16u * sizeof(uint32_t)));
    d.total_bytes         = off;
    return d;
}

// Analytical HBM2e weight-traffic formulas (useful for telemetry & benchmarks).
inline constexpr size_t dsv41_dedup_w1_weight_bytes(
    int32_t num_unique_exps, int32_t in_dim, int32_t inter_local
) noexcept {
    if (num_unique_exps <= 0 || in_dim <= 0 || inter_local <= 0) return 0;
    const size_t rows_per_exp = static_cast<size_t>(2) * static_cast<size_t>(inter_local);
    const size_t row_bytes    = static_cast<size_t>(in_dim / 2) + static_cast<size_t>((in_dim + 31) / 32);
    return static_cast<size_t>(num_unique_exps) * rows_per_exp * row_bytes;
}

inline constexpr size_t dsv41_dedup_w2_weight_bytes(
    int32_t num_unique_exps, int32_t out_dim, int32_t inter_local
) noexcept {
    if (num_unique_exps <= 0 || out_dim <= 0 || inter_local <= 0) return 0;
    const size_t row_bytes = static_cast<size_t>(inter_local / 2) + static_cast<size_t>((inter_local + 31) / 32);
    return static_cast<size_t>(num_unique_exps) * static_cast<size_t>(out_dim) * row_bytes;
}

} // namespace sybila
