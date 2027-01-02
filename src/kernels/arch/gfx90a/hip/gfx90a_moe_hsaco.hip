// SPDX-License-Identifier: GPL-3.0-only
// ============================================================================
// sybila_core (gfx90a): Tier-2 Level-3 AMDGCN MoE Decode `.hsaco` Dispatch
//
// Accelerates the two hottest live-prod MoE decode paths on MI250 / MI250X
// (CDNA2 / gfx90a) using 4 hand-assembled COV6 `_kp` AMDGCN microkernels
// (strict IEEE-754 RNE, FTZ=0, plain `-mcpu=gfx90a`, <= 56 VGPR + 0 AGPR,
// 0 B private scratch, 0 spills, ZERO atomics on G2/W2):
//
//   1. Qwen4 Block-128 FP8 E4M3FN MoE (`T = 1..4`, `hidden_size == 2048`,
//      `inter_local % 64 == 0`, arbitrary `topk`):
//      - `q4_moe_fp8_g1_swiglu_h2048_kp` (52 VGPR, 0 B LDS, 2-row x-reuse,
//        2-ahead `slc`, 1-cycle `v_pk_mul_f16(..., 256.0h)` + `v_dot2_f32_f16`)
//      - `q4_moe_fp8_g2_reduce_h2048_kp` (52 VGPR, 256 B LDS, 4-wave parallel
//        expert, ZERO atomics, writes exact 0.0f when all eid < 0)
//
//   2. NemoChonk MXFP4 Clamped-ReLU2 MoE (`T = 1..8`, `latent_K == 768`,
//      `inter_local % 64 == 0`, arbitrary `topk`, `SYBILA_MOE_ACT_CLAMPED_RELU2`):
//      - `nc_moe_mxfp4_w1_relu2_k768_kp` (52 VGPR, 5504 B bank-free LDS,
//        cached MXFP4 LUT -> FP32x2 + exact UE8M0 + 0-ULP Clamped-ReLU2)
//      - `nc_moe_mxfp4_w2_reduce_n768_kp` (56 VGPR, 2048 B LDS, ZERO barriers,
//        ZERO atomics, writes exact 0.0f when all eid < 0)
//
// Seamlessly delegates all unsupported shapes / T / act_mode / alignment /
// non-gfx90a devices / uncached hipGraph capture / `SYBILA_DISABLE_HSACO=1`
// to `sybila::kernels::cdna::*`.
// ============================================================================

#include "kernels/api/kernel_ops.hpp"
#include "kernels/arch/gfx90a/hip/gfx90a_hsaco_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila::kernels::gfx90a {

namespace detail {

inline bool is_ptr_aligned(const void* p, uintptr_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u;
}

// ----------------------------------------------------------------------------
// Packed KernArgs matching `emit_qwen4_moe_fp8_c2.py`
// ----------------------------------------------------------------------------
struct __attribute__((packed)) Q4MoeFp8G1Args {
    uint64_t x_bf16;      // 0x00: const u16* [T, 2048]
    uint64_t w13_fp8;     // 0x08: const u8*  [E, 2*inter_local, 2048]
    uint64_t s13_f32;     // 0x10: const f32* [E, 2*n_sc_l, 16]
    uint64_t topk_ids;    // 0x18: const i32* [T*topk]
    uint64_t inter_bf16;  // 0x20: u16*       [T*topk, inter_local]
    int32_t  inter_local; // 0x28
    int32_t  n_sc_l;      // 0x2C
    int32_t  topk;        // 0x30
    uint32_t _pad = 0u;   // 0x34
};
static_assert(sizeof(Q4MoeFp8G1Args) == 56u, "Q4MoeFp8G1Args must be 56 bytes");
static_assert(offsetof(Q4MoeFp8G1Args, x_bf16)      == 0x00u, "x_bf16 offset mismatch");
static_assert(offsetof(Q4MoeFp8G1Args, w13_fp8)     == 0x08u, "w13_fp8 offset mismatch");
static_assert(offsetof(Q4MoeFp8G1Args, s13_f32)     == 0x10u, "s13_f32 offset mismatch");
static_assert(offsetof(Q4MoeFp8G1Args, topk_ids)    == 0x18u, "topk_ids offset mismatch");
static_assert(offsetof(Q4MoeFp8G1Args, inter_bf16)  == 0x20u, "inter_bf16 offset mismatch");
static_assert(offsetof(Q4MoeFp8G1Args, inter_local) == 0x28u, "inter_local offset mismatch");
static_assert(offsetof(Q4MoeFp8G1Args, n_sc_l)      == 0x2Cu, "n_sc_l offset mismatch");
static_assert(offsetof(Q4MoeFp8G1Args, topk)        == 0x30u, "topk offset mismatch");

struct __attribute__((packed)) Q4MoeFp8G2Args {
    uint64_t inter_bf16;   // 0x00: const u16* [T*topk, inter_local]
    uint64_t w2_fp8;       // 0x08: const u8*  [E, 2048, inter_local]
    uint64_t s2_f32;       // 0x10: const f32* [E, 16, n_sc_l]
    uint64_t topk_ids;     // 0x18: const i32* [T*topk]
    uint64_t topk_weights; // 0x20: const f32* [T*topk]
    uint64_t out_f32;      // 0x28: f32*       [T, 2048]
    int32_t  inter_local;  // 0x30
    int32_t  n_sc_l;       // 0x34
    int32_t  topk;         // 0x38
    uint32_t _pad = 0u;    // 0x3C
};
static_assert(sizeof(Q4MoeFp8G2Args) == 64u, "Q4MoeFp8G2Args must be 64 bytes");
static_assert(offsetof(Q4MoeFp8G2Args, inter_bf16)   == 0x00u, "inter_bf16 offset mismatch");
static_assert(offsetof(Q4MoeFp8G2Args, w2_fp8)       == 0x08u, "w2_fp8 offset mismatch");
static_assert(offsetof(Q4MoeFp8G2Args, s2_f32)       == 0x10u, "s2_f32 offset mismatch");
static_assert(offsetof(Q4MoeFp8G2Args, topk_ids)     == 0x18u, "topk_ids offset mismatch");
static_assert(offsetof(Q4MoeFp8G2Args, topk_weights) == 0x20u, "topk_weights offset mismatch");
static_assert(offsetof(Q4MoeFp8G2Args, out_f32)      == 0x28u, "out_f32 offset mismatch");
static_assert(offsetof(Q4MoeFp8G2Args, inter_local)  == 0x30u, "inter_local offset mismatch");
static_assert(offsetof(Q4MoeFp8G2Args, n_sc_l)       == 0x34u, "n_sc_l offset mismatch");
static_assert(offsetof(Q4MoeFp8G2Args, topk)         == 0x38u, "topk offset mismatch");

// ----------------------------------------------------------------------------
// Packed KernArgs matching `emit_nc_moe_mxfp4_c2.py`
// ----------------------------------------------------------------------------
struct __attribute__((packed)) NcMoeMxfp4W1Args {
    uint64_t x_bf16;      // 0x00: const u16* [T, 768]
    uint64_t w1_u8;       // 0x08: const u8*  [E, inter_local, 384]
    uint64_t s1_u8;       // 0x10: const u8*  [E, inter_local, 24]
    uint64_t topk_ids;    // 0x18: const i32* [T*topk]
    uint64_t inter_bf16;  // 0x20: u16*       [T*topk, inter_local]
    uint64_t lut_ptr;     // 0x28: const u32* [256]
    int32_t  inter_local; // 0x30
    int32_t  topk;        // 0x34
    float    clamp_scale; // 0x38
    float    inv_scale;   // 0x3C
};
static_assert(sizeof(NcMoeMxfp4W1Args) == 64u, "NcMoeMxfp4W1Args must be 64 bytes");
static_assert(offsetof(NcMoeMxfp4W1Args, x_bf16)      == 0x00u, "x_bf16 offset mismatch");
static_assert(offsetof(NcMoeMxfp4W1Args, w1_u8)       == 0x08u, "w1_u8 offset mismatch");
static_assert(offsetof(NcMoeMxfp4W1Args, s1_u8)       == 0x10u, "s1_u8 offset mismatch");
static_assert(offsetof(NcMoeMxfp4W1Args, topk_ids)    == 0x18u, "topk_ids offset mismatch");
static_assert(offsetof(NcMoeMxfp4W1Args, inter_bf16)  == 0x20u, "inter_bf16 offset mismatch");
static_assert(offsetof(NcMoeMxfp4W1Args, lut_ptr)     == 0x28u, "lut_ptr offset mismatch");
static_assert(offsetof(NcMoeMxfp4W1Args, inter_local) == 0x30u, "inter_local offset mismatch");
static_assert(offsetof(NcMoeMxfp4W1Args, topk)        == 0x34u, "topk offset mismatch");
static_assert(offsetof(NcMoeMxfp4W1Args, clamp_scale) == 0x38u, "clamp_scale offset mismatch");
static_assert(offsetof(NcMoeMxfp4W1Args, inv_scale)   == 0x3Cu, "inv_scale offset mismatch");

struct __attribute__((packed)) NcMoeMxfp4W2Args {
    uint64_t inter_bf16;   // 0x00: const u16* [T*topk, inter_local]
    uint64_t w2_u8;        // 0x08: const u8*  [E, 768, inter_local/2]
    uint64_t s2_u8;        // 0x10: const u8*  [E, 768, inter_local/32]
    uint64_t topk_ids;     // 0x18: const i32* [T*topk]
    uint64_t topk_weights; // 0x20: const f32* [T*topk]
    uint64_t out_f32;      // 0x28: f32*       [T, 768]
    uint64_t lut_ptr;      // 0x30: const u32* [256]
    int32_t  inter_local;  // 0x38
    int32_t  topk;         // 0x3C
};
static_assert(sizeof(NcMoeMxfp4W2Args) == 64u, "NcMoeMxfp4W2Args must be 64 bytes");
static_assert(offsetof(NcMoeMxfp4W2Args, inter_bf16)   == 0x00u, "inter_bf16 offset mismatch");
static_assert(offsetof(NcMoeMxfp4W2Args, w2_u8)        == 0x08u, "w2_u8 offset mismatch");
static_assert(offsetof(NcMoeMxfp4W2Args, s2_u8)        == 0x10u, "s2_u8 offset mismatch");
static_assert(offsetof(NcMoeMxfp4W2Args, topk_ids)     == 0x18u, "topk_ids offset mismatch");
static_assert(offsetof(NcMoeMxfp4W2Args, topk_weights) == 0x20u, "topk_weights offset mismatch");
static_assert(offsetof(NcMoeMxfp4W2Args, out_f32)      == 0x28u, "out_f32 offset mismatch");
static_assert(offsetof(NcMoeMxfp4W2Args, lut_ptr)      == 0x30u, "lut_ptr offset mismatch");
static_assert(offsetof(NcMoeMxfp4W2Args, inter_local)  == 0x38u, "inter_local offset mismatch");
static_assert(offsetof(NcMoeMxfp4W2Args, topk)         == 0x3Cu, "topk offset mismatch");

inline HsacoDeviceSlot& q4_fp8_g1_slot() noexcept {
    static HsacoDeviceSlot s_slot;
    return s_slot;
}

inline HsacoDeviceSlot& q4_fp8_g2_slot() noexcept {
    static HsacoDeviceSlot s_slot;
    return s_slot;
}

inline HsacoDeviceSlot& nc_mxfp4_w1_slot() noexcept {
    static HsacoDeviceSlot s_slot;
    return s_slot;
}

inline HsacoDeviceSlot& nc_mxfp4_w2_slot() noexcept {
    static HsacoDeviceSlot s_slot;
    return s_slot;
}

} // namespace detail

// ============================================================================
// 1. Qwen4 FP8 Block-128 Decode G1 + SwiGLU
// ============================================================================
void sybila_moe_fp8_g1_swiglu(
    const void*    x_bf16,
    const uint8_t* w13_fp8,
    const float*   s13_f32,
    const int32_t* topk_ids,
    void*          inter_bf16,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        inter_local,
    int32_t        n_sc_l,
    int32_t        topk,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || inter_local <= 0 || hidden_size <= 0 || n_sc_l <= 0 || topk <= 0 ||
        x_bf16 == nullptr || w13_fp8 == nullptr || s13_f32 == nullptr ||
        topk_ids == nullptr || inter_bf16 == nullptr) {
        return;
    }

    const int32_t expected_n_sc_l = (inter_local + 127) >> 7;
    const bool shape_ok =
        (num_tokens >= 1 && num_tokens <= 4) &&
        (hidden_size == 2048) &&
        (inter_local >= 64 && (inter_local & 63) == 0 && (inter_local >> 1) <= 65535) &&
        (n_sc_l == 1 || n_sc_l == expected_n_sc_l) &&
        (topk >= 1 && topk <= 65535) &&
        // MI250 silicon-verified crossover: .hsaco wins 1.15x-1.28x on T>=2 or inter>=256
        (num_tokens >= 2 || inter_local >= 256);

    const bool align_ok =
        detail::is_ptr_aligned(x_bf16, 16u) &&
        detail::is_ptr_aligned(w13_fp8, 16u) &&
        detail::is_ptr_aligned(s13_f32, 4u) &&
        detail::is_ptr_aligned(topk_ids, 4u) &&
        detail::is_ptr_aligned(inter_bf16, 4u);

    if (shape_ok && align_ok) {
        hipFunction_t fn = get_cached_hsaco_fn(
            detail::q4_fp8_g1_slot(), "q4_moe_fp8_g1_swiglu_h2048_kp", stream);
        if (fn != nullptr) {
            detail::Q4MoeFp8G1Args args{};
            args.x_bf16      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(x_bf16));
            args.w13_fp8     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(w13_fp8));
            args.s13_f32     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(s13_f32));
            args.topk_ids    = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(topk_ids));
            args.inter_bf16  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(inter_bf16));
            args.inter_local = inter_local;
            args.n_sc_l      = n_sc_l;
            args.topk        = topk;
            args._pad        = 0u;

            const uint32_t grid_x = static_cast<uint32_t>(inter_local >> 1);
            const uint32_t grid_y = static_cast<uint32_t>(topk);
            const uint32_t grid_z = static_cast<uint32_t>(num_tokens);

            if (sybila::hsaco::HsacoRegistry::launch(
                    fn, grid_x, grid_y, grid_z, 64u, 1u, 1u, 0u, stream, args) == hipSuccess) {
                return;
            }
            (void)hipGetLastError();
        }
    }

    cdna::sybila_moe_fp8_g1_swiglu(
        x_bf16, w13_fp8, s13_f32, topk_ids, inter_bf16,
        num_tokens, hidden_size, inter_local, n_sc_l, topk, stream);
}

// ============================================================================
// 2. Qwen4 FP8 Block-128 Decode G2 + Zero-Atomic Reduce
// ============================================================================
void sybila_moe_fp8_g2_reduce(
    const void*    inter_bf16,
    const uint8_t* w2_fp8,
    const float*   s2_f32,
    const int32_t* topk_ids,
    const float*   topk_weights,
    float*         out_f32,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        inter_local,
    int32_t        n_sc_l,
    int32_t        topk,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || inter_local <= 0 || hidden_size <= 0 || n_sc_l <= 0 || topk <= 0 ||
        inter_bf16 == nullptr || w2_fp8 == nullptr || s2_f32 == nullptr ||
        topk_ids == nullptr || topk_weights == nullptr || out_f32 == nullptr) {
        return;
    }

    const int32_t expected_n_sc_l = (inter_local + 127) >> 7;
    const bool shape_ok =
        (num_tokens >= 1 && num_tokens <= 4) &&
        (hidden_size == 2048) &&
        (inter_local >= 64 && (inter_local & 63) == 0) &&
        (n_sc_l == 1 || n_sc_l == expected_n_sc_l) &&
        (topk >= 1) &&
        // MI250 silicon-verified: .hsaco wins on arbitrary topk!=8 and batched inter=128;
        // cdna parexp4w_topk8_kernel stays faster for T=1/inter>=256 with topk==8.
        ((topk != 8) || (inter_local == 128 && num_tokens >= 2));

    const uintptr_t w2_align = ((inter_local & 127) == 0) ? 16u : 8u;
    const bool align_ok =
        detail::is_ptr_aligned(inter_bf16, 16u) &&
        detail::is_ptr_aligned(w2_fp8, w2_align) &&
        detail::is_ptr_aligned(s2_f32, 4u) &&
        detail::is_ptr_aligned(topk_ids, 4u) &&
        detail::is_ptr_aligned(topk_weights, 4u) &&
        detail::is_ptr_aligned(out_f32, 4u);

    if (shape_ok && align_ok) {
        hipFunction_t fn = get_cached_hsaco_fn(
            detail::q4_fp8_g2_slot(), "q4_moe_fp8_g2_reduce_h2048_kp", stream);
        if (fn != nullptr) {
            detail::Q4MoeFp8G2Args args{};
            args.inter_bf16   = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(inter_bf16));
            args.w2_fp8       = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(w2_fp8));
            args.s2_f32       = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(s2_f32));
            args.topk_ids     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(topk_ids));
            args.topk_weights = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(topk_weights));
            args.out_f32      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(out_f32));
            args.inter_local  = inter_local;
            args.n_sc_l       = n_sc_l;
            args.topk         = topk;
            args._pad         = 0u;

            const uint32_t grid_x = 128u; // 2048 / 16 rows per CTA
            const uint32_t grid_y = static_cast<uint32_t>(num_tokens);

            if (sybila::hsaco::HsacoRegistry::launch(
                    fn, grid_x, grid_y, 1u, 256u, 1u, 1u, 0u, stream, args) == hipSuccess) {
                return;
            }
            (void)hipGetLastError();
        }
    }

    cdna::sybila_moe_fp8_g2_reduce(
        inter_bf16, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32,
        num_tokens, hidden_size, inter_local, n_sc_l, topk, stream);
}

// ============================================================================
// 3. NemoChonk MXFP4 Decode W1 + Clamped-ReLU2
// ============================================================================
void sybila_moe_mxfp4_w1(
    const void*    x_bf16,
    const uint8_t* w1_u8,
    const uint8_t* s1_u8,
    const int32_t* topk_ids,
    void*          inter_bf16,
    int32_t        num_tokens,
    int32_t        in_dim,
    int32_t        inter_local,
    int32_t        topk,
    int32_t        act_mode,
    float          act_param,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || in_dim <= 0 || inter_local <= 0 || topk <= 0 ||
        x_bf16 == nullptr || w1_u8 == nullptr || s1_u8 == nullptr ||
        topk_ids == nullptr || inter_bf16 == nullptr) {
        return;
    }

    const bool cdna_specialized =
        (topk == 10) &&
        (inter_local == 512 || inter_local == 1024 || inter_local == 2048 || inter_local == 4096);
    const bool shape_ok =
        (num_tokens >= 1 && num_tokens <= 8) &&
        (in_dim == 768) &&
        (inter_local >= 64 && (inter_local & 63) == 0 && (inter_local >> 5) <= 65535) &&
        (topk >= 1 && topk <= 65535) &&
        (act_mode == SYBILA_MOE_ACT_CLAMPED_RELU2) &&
        // Rule #1 MI250 silicon finding (live NemoChonk-95B TP=2, 56 MoE layers):
        // cdna::sybila_moe_mxfp4_w1 beats .hsaco by ~1.44 ms/step on specialized topk==10
        // power-of-2 shapes (matching w2_reduce below); .hsaco accelerates arbitrary topk/inter!
        !cdna_specialized;

    const bool align_ok =
        detail::is_ptr_aligned(x_bf16, 16u) &&
        detail::is_ptr_aligned(w1_u8, 16u) &&
        detail::is_ptr_aligned(topk_ids, 4u) &&
        detail::is_ptr_aligned(inter_bf16, 2u);

    if (shape_ok && align_ok) {
        int dev = -1;
        hipFunction_t fn = get_cached_hsaco_fn(
            detail::nc_mxfp4_w1_slot(), "nc_moe_mxfp4_w1_relu2_k768_kp", stream, &dev);
        const uint32_t* lut = (fn != nullptr) ? get_cached_mxfp4_bf16x2_lut(dev, stream) : nullptr;
        if (fn != nullptr && lut != nullptr) {
            const float eff_scale = (act_param > 0.0f) ? act_param : 16.0f;
            const float inv_scale = 1.0f / eff_scale;

            detail::NcMoeMxfp4W1Args args{};
            args.x_bf16      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(x_bf16));
            args.w1_u8       = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(w1_u8));
            args.s1_u8       = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(s1_u8));
            args.topk_ids    = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(topk_ids));
            args.inter_bf16  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(inter_bf16));
            args.lut_ptr     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(lut));
            args.inter_local = inter_local;
            args.topk        = topk;
            args.clamp_scale = eff_scale;
            args.inv_scale   = inv_scale;

            const uint32_t grid_x = static_cast<uint32_t>(inter_local >> 5); // 32 rows/CTA
            const uint32_t grid_y = static_cast<uint32_t>(topk);
            const uint32_t grid_z = static_cast<uint32_t>(num_tokens);

            if (sybila::hsaco::HsacoRegistry::launch(
                    fn, grid_x, grid_y, grid_z, 256u, 1u, 1u, 0u, stream, args) == hipSuccess) {
                return;
            }
            (void)hipGetLastError();
        }
    }

    cdna::sybila_moe_mxfp4_w1(
        x_bf16, w1_u8, s1_u8, topk_ids, inter_bf16,
        num_tokens, in_dim, inter_local, topk, act_mode, act_param, stream);
}

// ============================================================================
// 4. NemoChonk MXFP4 Decode W2 + Zero-Atomic Reduce
// ============================================================================
void sybila_moe_mxfp4_w2_reduce(
    const void*    inter_bf16,
    const uint8_t* w2_u8,
    const uint8_t* s2_u8,
    const int32_t* topk_ids,
    const float*   topk_weights,
    float*         out_f32,
    int32_t        num_tokens,
    int32_t        out_dim,
    int32_t        inter_local,
    int32_t        topk,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || out_dim <= 0 || inter_local <= 0 || topk <= 0 ||
        inter_bf16 == nullptr || w2_u8 == nullptr || s2_u8 == nullptr ||
        topk_ids == nullptr || topk_weights == nullptr || out_f32 == nullptr) {
        return;
    }

    const bool cdna_specialized =
        (topk == 10) &&
        (inter_local == 512 || inter_local == 1024 || inter_local == 2048 || inter_local == 4096);
    const bool shape_ok =
        (num_tokens >= 1 && num_tokens <= 8) &&
        (out_dim == 768) &&
        (inter_local >= 64 && (inter_local & 63) == 0) &&
        (topk >= 1) &&
        // Delegate NemoChonk topk==10 specialized shapes to cdna mrow_768 (faster on MI250);
        // accelerate all arbitrary topk / non-power-of-2 inter_local via zero-atomic .hsaco!
        !cdna_specialized;

    const uintptr_t w2_align = ((inter_local & 1023) == 0) ? 8u : 4u;
    const bool align_ok =
        detail::is_ptr_aligned(inter_bf16, 16u) &&
        detail::is_ptr_aligned(w2_u8, w2_align) &&
        detail::is_ptr_aligned(topk_ids, 4u) &&
        detail::is_ptr_aligned(topk_weights, 4u) &&
        detail::is_ptr_aligned(out_f32, 8u);

    if (shape_ok && align_ok) {
        int dev = -1;
        hipFunction_t fn = get_cached_hsaco_fn(
            detail::nc_mxfp4_w2_slot(), "nc_moe_mxfp4_w2_reduce_n768_kp", stream, &dev);
        const uint32_t* lut = (fn != nullptr) ? get_cached_mxfp4_bf16x2_lut(dev, stream) : nullptr;
        if (fn != nullptr && lut != nullptr) {
            detail::NcMoeMxfp4W2Args args{};
            args.inter_bf16   = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(inter_bf16));
            args.w2_u8        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(w2_u8));
            args.s2_u8        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(s2_u8));
            args.topk_ids     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(topk_ids));
            args.topk_weights = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(topk_weights));
            args.out_f32      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(out_f32));
            args.lut_ptr      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(lut));
            args.inter_local  = inter_local;
            args.topk         = topk;

            const uint32_t grid_x = 384u; // 768 / 2 rows per wave
            const uint32_t grid_y = static_cast<uint32_t>(num_tokens);

            if (sybila::hsaco::HsacoRegistry::launch(
                    fn, grid_x, grid_y, 1u, 64u, 1u, 1u, 0u, stream, args) == hipSuccess) {
                return;
            }
            (void)hipGetLastError();
        }
    }

    cdna::sybila_moe_mxfp4_w2_reduce(
        inter_bf16, w2_u8, s2_u8, topk_ids, topk_weights, out_f32,
        num_tokens, out_dim, inter_local, topk, stream);
}

} // namespace sybila::kernels::gfx90a
