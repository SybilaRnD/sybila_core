#include "kernels/api/kernel_ops.hpp"

// ============================================================================
// Tier 2: MI300X / MI325X (CDNA3 / gfx942: native FP8 MFMA, 8x XCD)
// Automatically inherits 100% of generic/ -> arch/cdna/ baseline.
// Binds native v_mfma_f32_16x16x32_fp8_fp8 + 8-XCD L2-swizzled overrides.
// ============================================================================

namespace sybila::kernels {

void register_gfx942_ops(OpTable& t) noexcept {
#if defined(SYBILA_ENABLE_ARCH_GFX942)
    // MXFP8 GEMM & LM-Head (native FP8 MFMA + 8-XCD L2 swizzle)
    SYBILA_BIND_OP(t, gemm, gemm_mxfp8_small_m,              gfx942);
    SYBILA_BIND_OP(t, gemm, gemm_mxfp8_packed_medm,          gfx942);
    SYBILA_BIND_OP(t, gemm, lm_head_mxfp8_greedy_argmax_f32, gfx942);
    SYBILA_BIND_OP(t, gemm, lm_head_mxfp8_logits_f32,        gfx942);

    // Block-128 FP8 MoE (2x throughput native FP8 MFMA + 8-XCD tile swizzle)
    SYBILA_BIND_OP(t, moe,  moe_fp8_g1_swiglu,               gfx942);
    SYBILA_BIND_OP(t, moe,  moe_fp8_g2_reduce,               gfx942);
    SYBILA_BIND_OP(t, moe,  moe_fp8_grouped_g1_swiglu,       gfx942);
    SYBILA_BIND_OP(t, moe,  moe_fp8_grouped_g2_reduce,       gfx942);

    // FP8 KV FlashAttention-2 Prefill (HD=128 native FP8 QK MFMA + 8-XCD swizzle)
    SYBILA_BIND_OP(t, std,  std_paged_gqa_prefill,           gfx942);
#else
    (void)t;
#endif
}

} // namespace sybila::kernels

extern "C" void sybila_plugin_register_gfx942(sybila::kernels::OpTable* t) noexcept {
    if (t != nullptr) sybila::kernels::register_gfx942_ops(*t);
}
