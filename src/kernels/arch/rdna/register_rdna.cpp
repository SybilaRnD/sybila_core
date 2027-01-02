#include "kernels/api/kernel_ops.hpp"

// ============================================================================
// Tier 2: RDNA3 / RDNA4 (gfx11xx / gfx12xx, Native Wave32 + Hardware WMMA)
// Automatically inherits 100% of generic/ portable Wave32/64 baseline and
// overlays hardware-accelerated Wave32 + WMMA kernels compiled for
// SYBILA_RDNA_ARCHS (e.g. gfx1100, gfx1201).
// ============================================================================

namespace sybila::kernels {

void register_rdna_ops(OpTable& t) noexcept {
#if defined(SYBILA_ENABLE_ARCH_RDNA)
    // Domain: gemm (Wave32 GEMV + Hardware Wave32 WMMA 16x16x16 + LM-Head)
    SYBILA_BIND_OP(t, gemm, gemm_bf16_small_m,            rdna);
    SYBILA_BIND_OP(t, gemm, gemm_bf16_small_m_strided,    rdna);
    SYBILA_BIND_OP(t, gemm, lm_head_greedy_argmax_f32,    rdna);
    SYBILA_BIND_OP(t, gemm, lm_head_logits_f32,           rdna);
    SYBILA_BIND_OP(t, gemm, gemm_mxfp8_small_m,           rdna);

    // Domain: std (Wave32 FA2 WMMA Prefill + Wave32 DPP Split-K FlashDecoding)
    SYBILA_BIND_OP(t, std,  std_paged_gqa_prefill,        rdna);
    SYBILA_BIND_OP(t, std,  std_paged_gqa_decode,         rdna);

    // Domain: moe (Wave32 Zero-LDS FP8 Block-128 & MXFP4 E2M1+UE8M0 Decode)
    SYBILA_BIND_OP(t, moe,  moe_fp8_g1_swiglu,            rdna);
    SYBILA_BIND_OP(t, moe,  moe_fp8_g2_reduce,            rdna);
    SYBILA_BIND_OP(t, moe,  moe_mxfp4_w1,                 rdna);
    SYBILA_BIND_OP(t, moe,  moe_mxfp4_w2_reduce,          rdna);

    // Domain: norm (Wave32 16B uint4 Single-Pass + 5-Step DPP Reductions)
    SYBILA_BIND_OP(t, norm, rmsnorm_bf16,                 rdna);
    SYBILA_BIND_OP(t, norm, residual_add_rmsnorm_bf16,    rdna);
#else
    (void)t;
#endif
}

} // namespace sybila::kernels

extern "C" void sybila_plugin_register_rdna(sybila::kernels::OpTable* t) noexcept {
    if (t != nullptr) sybila::kernels::register_rdna_ops(*t);
}
