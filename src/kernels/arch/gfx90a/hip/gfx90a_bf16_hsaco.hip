// SPDX-License-Identifier: GPL-3.0-only
// ============================================================================
// sybila_core (gfx90a): Tier-2 Level-3 AMDGCN Universal BF16 Decode `.hsaco`
//
// Accelerates `sybila_gemm_bf16_small_m` and `sybila_gemm_bf16_small_m_strided`
// on MI250 / MI250X (CDNA2 / gfx90a) across Qwen4, NemoChonk, Generic
// (Llama/Qwen3/Mistral/Gemma), and DSV4.1 using the 12 runtime-parameterized
// COV6 `_kp` AMDGCN MFMA `.hsaco` kernels (`bf16_dyn_m{8,16}_wk{1,2,4}_{b,f}_kp`):
//   - 16x16x64 BF16 `v_mfma_f32_16x16x16bf16_1k` with SADDR double-buffering
//   - `slc=1` streaming weight loads (`nt_weights != 0`)
//   - Full 64-bit pointer arithmetic (overflow-free for large vocab / weight matrices)
//   - Strict IEEE-754 RNE BF16 conversion (ties-to-even + NaN quiet bit)
//   - 44 VGPR + 4 AGPR (m8) / 52 VGPR + 4 AGPR (m16) -> full 32 waves/CU, 0 spills
//   - Seamless fallback to `sybila::kernels::cdna::sybila_gemm_bf16_small_m_strided`
//     on unsupported shapes/M/alignment/device, `nt_weights == 0`, hipGraph capture
//     before warm load, or `SYBILA_DISABLE_HSACO=1`.
// ============================================================================

#include "kernels/api/kernel_ops.hpp"
#include "kernels/arch/gfx90a/hip/gfx90a_hsaco_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila::kernels::gfx90a {

namespace detail {

// Packed 48 B KernArgs matching `emit_bf16_dyn_c2.py` (10 preloaded dwords + 1 s_load @ 0x28).
struct __attribute__((packed)) Bf16DynC2Args {
    uint64_t A;          // 0x00: const bf16* [M, a_stride]
    uint64_t B;          // 0x08: const bf16* [N, K]
    uint64_t C;          // 0x10: bf16* or float* [M, N]
    int32_t  M;          // 0x18: 1..16
    int32_t  N;          // 0x1C: N % 16 == 0
    int32_t  K;          // 0x20: K % (64 * waves_k) == 0
    int32_t  a_stride;   // 0x24: a_stride % 8 == 0 (BF16 elements)
    int32_t  a_col_off;  // 0x28: a_col_off % 8 == 0 (BF16 elements)
    uint32_t _pad = 0u;  // 0x2C: pad to 48 B
};

static_assert(sizeof(Bf16DynC2Args) == 48u, "Bf16DynC2Args must be 48 bytes");
static_assert(offsetof(Bf16DynC2Args, A)         == 0x00u, "A offset mismatch");
static_assert(offsetof(Bf16DynC2Args, B)         == 0x08u, "B offset mismatch");
static_assert(offsetof(Bf16DynC2Args, C)         == 0x10u, "C offset mismatch");
static_assert(offsetof(Bf16DynC2Args, M)         == 0x18u, "M offset mismatch");
static_assert(offsetof(Bf16DynC2Args, N)         == 0x1Cu, "N offset mismatch");
static_assert(offsetof(Bf16DynC2Args, K)         == 0x20u, "K offset mismatch");
static_assert(offsetof(Bf16DynC2Args, a_stride)  == 0x24u, "a_stride offset mismatch");
static_assert(offsetof(Bf16DynC2Args, a_col_off) == 0x28u, "a_col_off offset mismatch");

// Indexed by [m_idx: 0=m8, 1=m16][out_f32: 0=bf16, 1=fp32][wk_idx: 0=wk1, 1=wk2, 2=wk4].
inline constexpr const char* kBf16DynC2Stems[2][2][3] = {
    {
        { "bf16_dyn_m8_wk1_b_kp",  "bf16_dyn_m8_wk2_b_kp",  "bf16_dyn_m8_wk4_b_kp"  },
        { "bf16_dyn_m8_wk1_f_kp",  "bf16_dyn_m8_wk2_f_kp",  "bf16_dyn_m8_wk4_f_kp"  },
    },
    {
        { "bf16_dyn_m16_wk1_b_kp", "bf16_dyn_m16_wk2_b_kp", "bf16_dyn_m16_wk4_b_kp" },
        { "bf16_dyn_m16_wk1_f_kp", "bf16_dyn_m16_wk2_f_kp", "bf16_dyn_m16_wk4_f_kp" },
    },
};

inline constexpr uint32_t kBf16DynC2BlockX[3] = { 64u, 128u, 256u };

inline HsacoDeviceSlot& bf16_dyn_c2_slot(int m_idx, int f_idx, int wk_idx) noexcept {
    static HsacoDeviceSlot s_slots[2][2][3];
    return s_slots[m_idx][f_idx][wk_idx];
}

} // namespace detail

void sybila_gemm_bf16_small_m_strided(
    const void* A_bf16,
    int32_t     a_stride,
    int32_t     a_col_offset,
    const void* B_bf16,
    void*       C_out,
    int32_t     M,
    int32_t     N,
    int32_t     K,
    int32_t     out_is_f32,
    int32_t     nt_weights,
    hipStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;

    const bool ptrs_ok =
        (A_bf16 != nullptr) && (B_bf16 != nullptr) && (C_out != nullptr) &&
        (((reinterpret_cast<uintptr_t>(A_bf16) |
           reinterpret_cast<uintptr_t>(B_bf16) |
           reinterpret_cast<uintptr_t>(C_out)) & 15u) == 0u);

    // Rule #1 MI250 silicon crossover:
    //   - K >= 1536 (Q4 router/gdn_in/qkv/sh_gu/o_tp1, NC router/sh_gu, DSV): 1.03x-1.99x win
    //   - K >= 1024 && M >= 8 (Q4 o_tp2 M=8..16, DSV f32_out): 1.01x-1.39x win
    //   - Small K < 1024 (Q4 sh_dn K=256, NC up_lat K=768 / sh_dn K=512) & K=1024 M<8 stay on cdna!
    const bool shape_ok =
        (nt_weights != 0) &&
        (M >= 4 && M <= 16) &&
        (N >= 64 && (N & 15) == 0) &&
        (K >= 1024 && (K & 63) == 0) &&
        ((K >= 1536) || (M >= 8)) &&
        (a_stride >= 0 && (a_stride & 7) == 0) &&
        (a_col_offset >= 0 && (a_col_offset & 7) == 0);

    if (ptrs_ok && shape_ok) {
        int wk_idx = 0; // wk=1: K % 64 == 0 (e.g. NemoChonk TP4 up_proj K=192)
        if (K >= 512 && (K & 255) == 0) {
            wk_idx = 2; // wk=4: K >= 512 && K % 256 == 0 (4 waves/CTA, iters >= 2)
        } else if (K >= 128 && (K & 127) == 0) {
            wk_idx = 1; // wk=2: K >= 128 && K % 128 == 0 (2 waves/CTA)
        }

        const int m_idx = (M <= 8) ? 0 : 1;
        const int f_idx = (out_is_f32 != 0) ? 1 : 0;

        hipFunction_t fn = get_cached_hsaco_fn(
            detail::bf16_dyn_c2_slot(m_idx, f_idx, wk_idx),
            detail::kBf16DynC2Stems[m_idx][f_idx][wk_idx],
            stream);

        if (fn != nullptr) {
            detail::Bf16DynC2Args args{};
            args.A         = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(A_bf16));
            args.B         = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(B_bf16));
            args.C         = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(C_out));
            args.M         = M;
            args.N         = N;
            args.K         = K;
            args.a_stride  = a_stride;
            args.a_col_off = a_col_offset;
            args._pad      = 0u;

            const uint32_t grid_x  = static_cast<uint32_t>(N >> 4);
            const uint32_t block_x = detail::kBf16DynC2BlockX[wk_idx];

            if (sybila::hsaco::HsacoRegistry::launch(
                    fn, grid_x, 1u, 1u, block_x, 1u, 1u, 0u, stream, args) == hipSuccess) {
                return;
            }
            (void)hipGetLastError();
        }
    }

    cdna::sybila_gemm_bf16_small_m_strided(
        A_bf16, a_stride, a_col_offset, B_bf16, C_out,
        M, N, K, out_is_f32, nt_weights, stream);
}

void sybila_gemm_bf16_small_m(
    const void* A_bf16,
    const void* B_bf16,
    void*       C_out,
    int32_t     M,
    int32_t     N,
    int32_t     K,
    int32_t     out_is_f32,
    int32_t     nt_weights,
    hipStream_t stream
) {
    gfx90a::sybila_gemm_bf16_small_m_strided(
        A_bf16, K, 0, B_bf16, C_out, M, N, K, out_is_f32, nt_weights, stream);
}

} // namespace sybila::kernels::gfx90a
