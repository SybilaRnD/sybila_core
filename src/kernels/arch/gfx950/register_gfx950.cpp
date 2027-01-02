#include "kernels/api/kernel_ops.hpp"

// ============================================================================
// Tier 2: MI350X / MI355X (CDNA4 / gfx950: native OCP scaled MXFP4/MXFP8 MFMA,
// 2x K-depth BF16 MFMA, native v_dot2_f32_bf16, 8-XCD L2-swizzled scheduling)
// Automatically inherits 100% of generic/ -> arch/cdna/ baseline.
// ============================================================================

namespace sybila::kernels {

void register_gfx950_ops(OpTable& t) noexcept {
#if defined(SYBILA_ENABLE_ARCH_GFX950)
    // Native CDNA4 BF16 v_dot2_f32_bf16 + v_mfma_f32_16x16x32_bf16 + 8-XCD swizzle
    SYBILA_BIND_OP(t, gemm, gemm_bf16_small_m,                gfx950);
    SYBILA_BIND_OP(t, gemm, gemm_bf16_small_m_strided,        gfx950);

    // Native CDNA4 OCP E4M3FN + UE8M0 scaled MFMA & 8-XCD LM-head
    SYBILA_BIND_OP(t, gemm, gemm_mxfp8_small_m,               gfx950);
    SYBILA_BIND_OP(t, gemm, lm_head_mxfp8_greedy_argmax_f32,  gfx950);

    // Native CDNA4 OCP scaled MFMA MXFP4/FP8 Grouped & Dedup MoE
    SYBILA_BIND_OP(t, moe,  moe_mxfp4_grouped_w1,             gfx950);
    SYBILA_BIND_OP(t, moe,  moe_mxfp4_grouped_w2_reduce,      gfx950);
    SYBILA_BIND_OP(t, moe,  moe_mxfp4_dedup_w1_swiglu,        gfx950);
    SYBILA_BIND_OP(t, moe,  moe_mxfp4_dedup_w2_reduce,        gfx950);
    SYBILA_BIND_OP(t, moe,  moe_fp8_grouped_g1_swiglu,        gfx950);
    SYBILA_BIND_OP(t, moe,  moe_fp8_grouped_g2_reduce,        gfx950);
#else
    (void)t;
#endif
}

} // namespace sybila::kernels

extern "C" void sybila_plugin_register_gfx950(sybila::kernels::OpTable* t) noexcept {
    if (t != nullptr) sybila::kernels::register_gfx950_ops(*t);
}
