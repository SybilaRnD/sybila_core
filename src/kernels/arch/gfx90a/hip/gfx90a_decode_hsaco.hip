// SPDX-License-Identifier: GPL-3.0-only
// ============================================================================
// sybila_core (gfx90a): Tier-2 Level-3 AMDGCN Non-MoE Decode `.hsaco` Dispatch
//
// Accelerates the hottest non-MoE decode ops for Qwen4, NemoChonk, and DSV4.1
// on MI250 / MI250X (CDNA2 / gfx90a) using 6 hand-assembled COV6 `_kp` AMDGCN
// microkernels emitted by `asm_gen/emit_q4_nc_decode_c3.py` (strict IEEE-754
// RNE, FTZ=0, plain `-mcpu=gfx90a`, NO `:xnack-`, <= 56 VGPR + 0 AGPR,
// 0 B private scratch, 0 spills, MI200 ISA Table 26 DLop-safe):
//
//   1. `sybila_lm_head_greedy_argmax_f32` (`T = 1..4`, any `H % 256 == 0`):
//      - `q4nc_c3_lm_head_bf16_h2048_m1_kp` (52 VGPR, 32 B LDS -> 32 waves/CU,
//        dedicated H=2048 VGPR-cached `x` + cross-row 2-ahead `slc` streaming)
//      - `q4nc_c3_lm_head_bf16_h2048_m4_kp` (56 VGPR, 16 KiB LDS -> 16 waves/CU,
//        bank-free LDS `x` + 2-ahead 3-buf `slc` ring + `v_pk_fma_f32`)
//
//   2. `sybila_lm_head_mxfp8_greedy_argmax_f32` (`T = 1..4`, any `H % 256 == 0`):
//      - `q4nc_c3_lm_head_mxfp8_m1_kp` (56 VGPR, 10 KiB bank-free FP16x2 LDS ->
//        24 waves/CU, 2-ahead `slc`, hazard-free dual-acc `v_dot2_f32_f16`)
//      - `q4nc_c3_lm_head_mxfp8_m4_kp` (56 VGPR, 40 KiB bank-free FP16x2 LDS,
//        1024-thr 16-wave CTA -> 16 waves/CU, 4x `cdna` occupancy on H=5120!)
//
//   3. `sybila_hc_mix_down_inj` & `sybila_hc_mix_up_reduce` (Qwen4 `T = 1..4`,
//      80x per forward pass):
//      - `q4nc_c3_hc_mix_down_inj_kp` (52 VGPR, 128 B LDS, 8-wave split-K -> 20 waves/CU)
//      - `q4nc_c3_hc_mix_up_reduce_kp` (56 VGPR, 0 B LDS, 32-lane/row -> 10 waves/CU)
//
// Seamlessly delegates all unsupported shapes / T / alignment / non-gfx90a
// devices / uncached hipGraph capture / `SYBILA_DISABLE_HSACO=1` to
// `sybila::kernels::cdna::*`.
// ============================================================================

#include "kernels/api/kernel_ops.hpp"
#include "kernels/arch/gfx90a/hip/gfx90a_hsaco_cache.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila::kernels::gfx90a {

namespace detail {

inline bool is_aligned_decode(const void* p, uintptr_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u;
}

inline int32_t get_gfx90a_cu_count(int dev) noexcept {
    if (dev < 0 || dev >= 64) return 104;
    static std::atomic<int32_t> s_cu[64];
    int32_t c = s_cu[dev].load(std::memory_order_relaxed);
    if (c <= 0) {
        int attr = 0;
        if (hipDeviceGetAttribute(&attr, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && attr > 0) {
            c = static_cast<int32_t>(attr);
        } else {
            (void)hipGetLastError();
            c = 104;
        }
        s_cu[dev].store(c, std::memory_order_relaxed);
    }
    return c;
}

// ----------------------------------------------------------------------------
// Packed KernArgs matching `emit_q4_nc_decode_c3.py`
// ----------------------------------------------------------------------------
struct __attribute__((packed)) LmHeadBf16C3Args {
    uint64_t x_bf16;       // 0x00: const u16* [T, H]
    uint64_t w_bf16;       // 0x08: const u16* [V, H]
    uint64_t row_best_u64; // 0x10: u64*       [T]
    int32_t  num_tokens;   // 0x18: 1..4
    int32_t  hidden_size;  // 0x1C: H % 256 == 0
    int32_t  vocab_local;  // 0x20: V >= 1
    int32_t  vocab_offset; // 0x24: global token id offset
    int32_t  grid_x;       // 0x28: persistent CTA count
    uint32_t _pad = 0u;    // 0x2C: pad to 48 B
};
static_assert(sizeof(LmHeadBf16C3Args) == 48u, "LmHeadBf16C3Args must be 48 bytes");
static_assert(offsetof(LmHeadBf16C3Args, x_bf16)       == 0x00u, "x_bf16 offset mismatch");
static_assert(offsetof(LmHeadBf16C3Args, w_bf16)       == 0x08u, "w_bf16 offset mismatch");
static_assert(offsetof(LmHeadBf16C3Args, row_best_u64) == 0x10u, "row_best_u64 offset mismatch");
static_assert(offsetof(LmHeadBf16C3Args, num_tokens)   == 0x18u, "num_tokens offset mismatch");
static_assert(offsetof(LmHeadBf16C3Args, hidden_size)  == 0x1Cu, "hidden_size offset mismatch");
static_assert(offsetof(LmHeadBf16C3Args, vocab_local)  == 0x20u, "vocab_local offset mismatch");
static_assert(offsetof(LmHeadBf16C3Args, vocab_offset) == 0x24u, "vocab_offset offset mismatch");
static_assert(offsetof(LmHeadBf16C3Args, grid_x)       == 0x28u, "grid_x offset mismatch");

struct __attribute__((packed)) LmHeadMxfp8C3Args {
    uint64_t x_bf16;       // 0x00: const u16* [T, H]
    uint64_t w_fp8;        // 0x08: const u8*  [V, H]
    uint64_t w_scale;      // 0x10: const u8*  [V, H/32]
    uint64_t row_best_u64; // 0x18: u64*       [T]
    int32_t  num_tokens;   // 0x20: 1..4
    int32_t  hidden_size;  // 0x24: H % 256 == 0
    int32_t  vocab_local;  // 0x28: V >= 1
    int32_t  vocab_offset; // 0x2C: global token id offset
    int32_t  grid_x;       // 0x30: persistent CTA count
    uint32_t _pad = 0u;    // 0x34: pad to 56 B
};
static_assert(sizeof(LmHeadMxfp8C3Args) == 56u, "LmHeadMxfp8C3Args must be 56 bytes");
static_assert(offsetof(LmHeadMxfp8C3Args, x_bf16)       == 0x00u, "x_bf16 offset mismatch");
static_assert(offsetof(LmHeadMxfp8C3Args, w_fp8)        == 0x08u, "w_fp8 offset mismatch");
static_assert(offsetof(LmHeadMxfp8C3Args, w_scale)      == 0x10u, "w_scale offset mismatch");
static_assert(offsetof(LmHeadMxfp8C3Args, row_best_u64) == 0x18u, "row_best_u64 offset mismatch");
static_assert(offsetof(LmHeadMxfp8C3Args, num_tokens)   == 0x20u, "num_tokens offset mismatch");
static_assert(offsetof(LmHeadMxfp8C3Args, hidden_size)  == 0x24u, "hidden_size offset mismatch");
static_assert(offsetof(LmHeadMxfp8C3Args, vocab_local)  == 0x28u, "vocab_local offset mismatch");
static_assert(offsetof(LmHeadMxfp8C3Args, vocab_offset) == 0x2Cu, "vocab_offset offset mismatch");
static_assert(offsetof(LmHeadMxfp8C3Args, grid_x)       == 0x30u, "grid_x offset mismatch");

struct __attribute__((packed)) HcMixDownInjC3Args {
    uint64_t h_norm_bf16; // 0x00: const u16* [T, 8192]
    uint64_t w_down_inj;  // 0x08: const u16* [260, 8192]
    uint64_t d_out_bf16;  // 0x10: u16*       [T, 256]
    uint64_t inj_out_f32; // 0x18: f32*       [T, 4] (nullable)
    int32_t  num_tokens;  // 0x20: 1..4
    uint32_t _pad = 0u;   // 0x24: pad to 40 B
};
static_assert(sizeof(HcMixDownInjC3Args) == 40u, "HcMixDownInjC3Args must be 40 bytes");
static_assert(offsetof(HcMixDownInjC3Args, h_norm_bf16) == 0x00u, "h_norm_bf16 offset mismatch");
static_assert(offsetof(HcMixDownInjC3Args, w_down_inj)  == 0x08u, "w_down_inj offset mismatch");
static_assert(offsetof(HcMixDownInjC3Args, d_out_bf16)  == 0x10u, "d_out_bf16 offset mismatch");
static_assert(offsetof(HcMixDownInjC3Args, inj_out_f32) == 0x18u, "inj_out_f32 offset mismatch");
static_assert(offsetof(HcMixDownInjC3Args, num_tokens)  == 0x20u, "num_tokens offset mismatch");

struct __attribute__((packed)) HcMixUpReduceC3Args {
    uint64_t d_bf16;         // 0x00: const u16* [T, 256]
    uint64_t h_norm_bf16;    // 0x08: const u16* [T, 8192]
    uint64_t w_up_bf16;      // 0x10: const u16* [8192, 256]
    uint64_t mixed_out_bf16; // 0x18: u16*       [T, 2048]
    int32_t  num_tokens;     // 0x20: 1..4
    uint32_t _pad = 0u;      // 0x24: pad to 40 B
};
static_assert(sizeof(HcMixUpReduceC3Args) == 40u, "HcMixUpReduceC3Args must be 40 bytes");
static_assert(offsetof(HcMixUpReduceC3Args, d_bf16)         == 0x00u, "d_bf16 offset mismatch");
static_assert(offsetof(HcMixUpReduceC3Args, h_norm_bf16)    == 0x08u, "h_norm_bf16 offset mismatch");
static_assert(offsetof(HcMixUpReduceC3Args, w_up_bf16)      == 0x10u, "w_up_bf16 offset mismatch");
static_assert(offsetof(HcMixUpReduceC3Args, mixed_out_bf16) == 0x18u, "mixed_out_bf16 offset mismatch");
static_assert(offsetof(HcMixUpReduceC3Args, num_tokens)     == 0x20u, "num_tokens offset mismatch");

inline HsacoDeviceSlot& lm_head_bf16_m1_slot() noexcept {
    static HsacoDeviceSlot s_slot;
    return s_slot;
}

inline HsacoDeviceSlot& lm_head_bf16_m4_slot() noexcept {
    static HsacoDeviceSlot s_slot;
    return s_slot;
}

inline HsacoDeviceSlot& lm_head_mxfp8_m1_slot() noexcept {
    static HsacoDeviceSlot s_slot;
    return s_slot;
}

inline HsacoDeviceSlot& lm_head_mxfp8_m4_slot() noexcept {
    static HsacoDeviceSlot s_slot;
    return s_slot;
}

inline HsacoDeviceSlot& hc_mix_down_inj_slot() noexcept {
    static HsacoDeviceSlot s_slot;
    return s_slot;
}

inline HsacoDeviceSlot& hc_mix_up_reduce_slot() noexcept {
    static HsacoDeviceSlot s_slot;
    return s_slot;
}

} // namespace detail

// ============================================================================
// 1. BF16 LM-Head Greedy Argmax FP32 (`T = 1..4`, `H % 256 == 0`)
// ============================================================================
void sybila_lm_head_greedy_argmax_f32(
    const void* x_bf16,
    const void* lm_head_bf16,
    uint64_t*   row_best_u64,
    int32_t     num_tokens,
    int32_t     hidden_size,
    int32_t     vocab_local,
    int32_t     vocab_offset,
    hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || vocab_local <= 0) return;

    // Rule #1 MI250 silicon crossover:
    //   - H >= 3072, T == 1 (NC 581 us 1.06x, DSV 965 us 1.03x)
    //   - H >= 3072, T <= 4 fitting in 16 KiB LDS (NC T=2 588 us 1.05x)
    //   - H == 2048 & >16 KiB LDS cases stay on cdna (already 1385 GB/s).
    const bool bf16_hsaco_fast =
        (hidden_size >= 3072) &&
        ((num_tokens == 1) ||
         (num_tokens <= 4 &&
          static_cast<int64_t>(num_tokens) * static_cast<int64_t>(hidden_size) * 2LL <= 16384LL));

    const bool eligible =
        bf16_hsaco_fast &&
        (x_bf16 != nullptr) && (lm_head_bf16 != nullptr) && (row_best_u64 != nullptr) &&
        detail::is_aligned_decode(x_bf16, 16u) &&
        detail::is_aligned_decode(lm_head_bf16, 16u) &&
        detail::is_aligned_decode(row_best_u64, 8u) &&
        (hidden_size >= 256 && (hidden_size & 255) == 0);

    if (eligible) {
        int dev = -1;
        const bool is_m1 = (num_tokens == 1);
        hipFunction_t fn = get_cached_hsaco_fn(
            is_m1 ? detail::lm_head_bf16_m1_slot() : detail::lm_head_bf16_m4_slot(),
            is_m1 ? "q4nc_c3_lm_head_bf16_h2048_m1_kp" : "q4nc_c3_lm_head_bf16_h2048_m4_kp",
            stream, &dev);

        if (fn != nullptr) {
            const int32_t cu_count = detail::get_gfx90a_cu_count(dev);
            const int64_t max_ctas = (static_cast<int64_t>(vocab_local) + 3LL) >> 2;
            const int64_t cap_ctas = static_cast<int64_t>(is_m1 ? (8 * cu_count) : (4 * cu_count));
            const int32_t grid_x   = static_cast<int32_t>((max_ctas < cap_ctas) ? max_ctas : cap_ctas);

            detail::LmHeadBf16C3Args args{};
            args.x_bf16       = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(x_bf16));
            args.w_bf16       = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(lm_head_bf16));
            args.row_best_u64 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(row_best_u64));
            args.num_tokens   = num_tokens;
            args.hidden_size  = hidden_size;
            args.vocab_local  = vocab_local;
            args.vocab_offset = vocab_offset;
            args.grid_x       = grid_x;
            args._pad         = 0u;

            if (sybila::hsaco::HsacoRegistry::launch(
                    fn, static_cast<uint32_t>(grid_x), 1u, 1u, 256u, 1u, 1u, 0u, stream, args) == hipSuccess) {
                return;
            }
            (void)hipGetLastError();
        }
    }

    cdna::sybila_lm_head_greedy_argmax_f32(
        x_bf16, lm_head_bf16, row_best_u64,
        num_tokens, hidden_size, vocab_local, vocab_offset, stream);
}

// ============================================================================
// 2. MXFP8 LM-Head Greedy Argmax FP32 (`T = 1..4`, `H % 256 == 0`)
// ============================================================================
void sybila_lm_head_mxfp8_greedy_argmax_f32(
    const void*    x_bf16,
    const uint8_t* lm_head_fp8_u8,
    const uint8_t* lm_head_scale_u8,
    uint64_t*      row_best_u64,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        vocab_local,
    int32_t        vocab_offset,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || vocab_local <= 0) return;

    // Rule #1 MI250 silicon crossover:
    //   - H <= 4096 (Q4 H=2048: 1.71x-2.02x, NC H=3072: 1.01x-1.85x)
    //   - H > 4096 with T >= 3 (DSV H=5120 T=4: 1.22x; T=1..2 stay on cdna @ 1250 GB/s).
    const bool mxfp8_hsaco_fast =
        (num_tokens >= 1 && num_tokens <= 4) &&
        ((hidden_size <= 4096) || (num_tokens >= 3));

    const bool eligible =
        mxfp8_hsaco_fast &&
        (x_bf16 != nullptr) && (lm_head_fp8_u8 != nullptr) &&
        (lm_head_scale_u8 != nullptr) && (row_best_u64 != nullptr) &&
        detail::is_aligned_decode(x_bf16, 16u) &&
        detail::is_aligned_decode(lm_head_fp8_u8, 16u) &&
        detail::is_aligned_decode(row_best_u64, 8u) &&
        (hidden_size >= 256 && (hidden_size & 255) == 0);

    if (eligible) {
        int dev = -1;
        const bool is_m1 = (num_tokens == 1);
        hipFunction_t fn = get_cached_hsaco_fn(
            is_m1 ? detail::lm_head_mxfp8_m1_slot() : detail::lm_head_mxfp8_m4_slot(),
            is_m1 ? "q4nc_c3_lm_head_mxfp8_m1_kp" : "q4nc_c3_lm_head_mxfp8_m4_kp",
            stream, &dev);

        if (fn != nullptr) {
            const int32_t  cu_count = detail::get_gfx90a_cu_count(dev);
            const int64_t  max_ctas = is_m1 ? ((static_cast<int64_t>(vocab_local) + 15LL) >> 4)
                                            : ((static_cast<int64_t>(vocab_local) + 63LL) >> 6);
            const int64_t  cap_ctas = static_cast<int64_t>(is_m1 ? (6 * cu_count) : cu_count);
            const int32_t  grid_x   = static_cast<int32_t>((max_ctas < cap_ctas) ? max_ctas : cap_ctas);
            const uint32_t block_x  = is_m1 ? 256u : 1024u;

            detail::LmHeadMxfp8C3Args args{};
            args.x_bf16       = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(x_bf16));
            args.w_fp8        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(lm_head_fp8_u8));
            args.w_scale      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(lm_head_scale_u8));
            args.row_best_u64 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(row_best_u64));
            args.num_tokens   = num_tokens;
            args.hidden_size  = hidden_size;
            args.vocab_local  = vocab_local;
            args.vocab_offset = vocab_offset;
            args.grid_x       = grid_x;
            args._pad         = 0u;

            if (sybila::hsaco::HsacoRegistry::launch(
                    fn, static_cast<uint32_t>(grid_x), 1u, 1u, block_x, 1u, 1u, 0u, stream, args) == hipSuccess) {
                return;
            }
            (void)hipGetLastError();
        }
    }

    cdna::sybila_lm_head_mxfp8_greedy_argmax_f32(
        x_bf16, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64,
        num_tokens, hidden_size, vocab_local, vocab_offset, stream);
}

// ============================================================================
// 3. Qwen4 4-Stream HyperConnection Mix Down + Inj (`T = 1..4`)
// ============================================================================
void sybila_hc_mix_down_inj(
    const void* h_norm_bf16,
    const void* w_down_inj,
    void*       d_out_bf16,
    float*      inj_out_f32,
    int32_t     num_tokens,
    hipStream_t stream
) {
    if (num_tokens <= 0) return;

    // Rule #1 MI250 silicon crossover: no-inj T=1 wins (4.02 -> 3.77 us, 1.07x);
    // inj & T >= 2 stay on Wave C2 cdna kernel (3.68 / 4.77 / 7.41 us).
    const bool eligible =
        (num_tokens == 1) && (inj_out_f32 == nullptr) &&
        (h_norm_bf16 != nullptr) && (w_down_inj != nullptr) && (d_out_bf16 != nullptr) &&
        detail::is_aligned_decode(h_norm_bf16, 16u) &&
        detail::is_aligned_decode(w_down_inj, 16u) &&
        detail::is_aligned_decode(d_out_bf16, 2u);

    if (eligible) {
        hipFunction_t fn = get_cached_hsaco_fn(
            detail::hc_mix_down_inj_slot(), "q4nc_c3_hc_mix_down_inj_kp", stream);
        if (fn != nullptr) {
            detail::HcMixDownInjC3Args args{};
            args.h_norm_bf16 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h_norm_bf16));
            args.w_down_inj  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(w_down_inj));
            args.d_out_bf16  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_out_bf16));
            args.inj_out_f32 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(inj_out_f32));
            args.num_tokens  = num_tokens;
            args._pad        = 0u;

            const uint32_t grid_x = (inj_out_f32 != nullptr) ? 260u : 256u;
            if (sybila::hsaco::HsacoRegistry::launch(
                    fn, grid_x, 1u, 1u, 512u, 1u, 1u, 0u, stream, args) == hipSuccess) {
                return;
            }
            (void)hipGetLastError();
        }
    }

    cdna::sybila_hc_mix_down_inj(
        h_norm_bf16, w_down_inj, d_out_bf16, inj_out_f32, num_tokens, stream);
}

// ============================================================================
// 4. Qwen4 4-Stream HyperConnection Mix Up + Reduce (`T = 1..4`)
// ============================================================================
void sybila_hc_mix_up_reduce(
    const void* d_bf16,
    const void* h_norm_bf16,
    const void* w_up_bf16,
    void*       mixed_out_bf16,
    int32_t     num_tokens,
    hipStream_t stream
) {
    if (num_tokens <= 0) return;

    // Rule #1 MI250 silicon crossover: T=1 wins (4.58 -> 4.00 us, 1.15x);
    // T >= 2 stay on Wave C2 cdna kernel (5.10 / 8.32 us).
    const bool eligible =
        (num_tokens == 1) &&
        (d_bf16 != nullptr) && (h_norm_bf16 != nullptr) &&
        (w_up_bf16 != nullptr) && (mixed_out_bf16 != nullptr) &&
        detail::is_aligned_decode(d_bf16, 16u) &&
        detail::is_aligned_decode(h_norm_bf16, 16u) &&
        detail::is_aligned_decode(w_up_bf16, 16u) &&
        detail::is_aligned_decode(mixed_out_bf16, 4u);

    if (eligible) {
        hipFunction_t fn = get_cached_hsaco_fn(
            detail::hc_mix_up_reduce_slot(), "q4nc_c3_hc_mix_up_reduce_kp", stream);
        if (fn != nullptr) {
            detail::HcMixUpReduceC3Args args{};
            args.d_bf16         = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_bf16));
            args.h_norm_bf16    = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h_norm_bf16));
            args.w_up_bf16      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(w_up_bf16));
            args.mixed_out_bf16 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(mixed_out_bf16));
            args.num_tokens     = num_tokens;
            args._pad           = 0u;

            if (sybila::hsaco::HsacoRegistry::launch(
                    fn, 1024u, 1u, 1u, 64u, 1u, 1u, 0u, stream, args) == hipSuccess) {
                return;
            }
            (void)hipGetLastError();
        }
    }

    cdna::sybila_hc_mix_up_reduce(
        d_bf16, h_norm_bf16, w_up_bf16, mixed_out_bf16, num_tokens, stream);
}

} // namespace sybila::kernels::gfx90a
