#include "kernels/api/kernel_ops.hpp"

// ============================================================================
// Tier 2: MI250 / MI250X (CDNA2 / gfx90a) Chip-Specific Overrides
// Automatically inherits 100% of generic/ -> arch/cdna/ plus all 124 gfx90a
// AMDGCN .s -> .hsaco microkernels. Only gfx90a-exclusive HIP overrides live here.
// ============================================================================

namespace sybila::kernels {

#ifdef SYBILA_ENABLE_ARCH_GFX90A
namespace gfx90a {
void warmup_gfx90a_tier2_hsacos_current_device() noexcept;
}
#endif

void register_gfx90a_ops(OpTable& t) noexcept {
#ifdef SYBILA_ENABLE_ARCH_GFX90A
    set_arch_warmup_hook(ArchId::kGfx90a, &gfx90a::warmup_gfx90a_tier2_hsacos_current_device);
    SYBILA_BIND_OP(t, gemm, gemm_bf16_small_m,                         gfx90a);
    SYBILA_BIND_OP(t, gemm, gemm_bf16_small_m_strided,                 gfx90a);
    SYBILA_BIND_OP(t, gemm, lm_head_greedy_argmax_f32,                 gfx90a);
    SYBILA_BIND_OP(t, gemm, lm_head_mxfp8_greedy_argmax_f32,           gfx90a);
    SYBILA_BIND_OP(t, gemm, prepack_mxfp8_nt2,                         gfx90a);
    SYBILA_BIND_OP(t, gemm, dequant_mxfp8_packed_to_bf16,              gfx90a);
    SYBILA_BIND_OP(t, gemm, gemm_mxfp8_packed_medm,                    gfx90a);
    SYBILA_BIND_OP(t, gemm, prepack_mxfp4_unified,                     gfx90a);
    SYBILA_BIND_OP(t, gemm, prepack_bf16_p16,                          gfx90a);
    SYBILA_BIND_OP(t, gemm, dsv41_router_topk_plan,                    gfx90a);
    SYBILA_BIND_OP(t, moe,  dsv41_router_topk_vl,                      gfx90a);
    SYBILA_BIND_OP(t, gemm, dsv41_reduce_splitk_wqa_qkv_norm_swa,      gfx90a);
    SYBILA_BIND_OP(t, gemm, dsv41_reduce_splitk_dspark_ctx_kv_3layer,  gfx90a);
    SYBILA_BIND_OP(t, mla,  mla_decode_indexer_logits,                 gfx90a);
    SYBILA_BIND_OP(t, mla,  mla_mask_logits_candidates,                gfx90a);
    SYBILA_BIND_OP(t, mla,  dspark_markov_step,                        gfx90a);
    SYBILA_BIND_OP(t, norm, mhc_prenorm_sinkhorn,                      gfx90a);
    SYBILA_BIND_OP(t, norm, hc_mix_down_inj,                           gfx90a);
    SYBILA_BIND_OP(t, norm, hc_mix_up_reduce,                          gfx90a);
    SYBILA_BIND_OP(t, moe,  dsv41_router_gemm_topk_fused,              gfx90a);
    SYBILA_BIND_OP(t, moe,  moe_fp8_g1_swiglu,                         gfx90a);
    SYBILA_BIND_OP(t, moe,  moe_fp8_g2_reduce,                         gfx90a);
    SYBILA_BIND_OP(t, moe,  moe_mxfp4_w1,                              gfx90a);
    SYBILA_BIND_OP(t, moe,  moe_mxfp4_w2_reduce,                       gfx90a);
    SYBILA_BIND_OP(t, moe,  moe_mxfp4_dedup_w1_swiglu,                 gfx90a);
    SYBILA_BIND_OP(t, moe,  moe_mxfp4_dedup_w2_reduce,                 gfx90a);
#else
    (void)t;
#endif
}

} // namespace sybila::kernels

extern "C" void sybila_plugin_register_gfx90a(sybila::kernels::OpTable* t) noexcept {
    if (t != nullptr) sybila::kernels::register_gfx90a_ops(*t);
}
