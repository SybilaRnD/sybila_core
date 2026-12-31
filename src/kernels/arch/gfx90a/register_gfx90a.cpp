#include "kernels/api/kernel_ops.hpp"

// ============================================================================
// Tier 2: MI250 / MI250X (CDNA2 / gfx90a) Chip-Specific Overrides
// Automatically inherits 100% of generic/ -> arch/cdna/ (all 14 MFMA/Wave64
// turbo TUs) plus the 118 gfx90a AMDGCN .s -> .hsaco microkernels!
// Add only gfx90a-exclusive HIP overrides here when diverging from arch/cdna/.
// ============================================================================

namespace sybila::kernels {

void register_gfx90a_ops(OpTable& t) noexcept {
#ifdef SYBILA_ENABLE_ARCH_GFX90A
    t.prepack_mxfp8_nt2                       = &gfx90a::sybila_prepack_mxfp8_nt2;
    t.dequant_mxfp8_packed_to_bf16            = &gfx90a::sybila_dequant_mxfp8_packed_to_bf16;
    t.gemm_mxfp8_packed_medm                  = &gfx90a::sybila_gemm_mxfp8_packed_medm;
    t.prepack_mxfp4_unified                   = &gfx90a::sybila_prepack_mxfp4_unified;
    t.prepack_bf16_p16                        = &gfx90a::sybila_prepack_bf16_p16;
    t.dsv41_router_topk_plan                  = &gfx90a::sybila_dsv41_router_topk_plan;
    t.dsv41_reduce_splitk_wqa_qkv_norm_swa    = &gfx90a::sybila_dsv41_reduce_splitk_wqa_qkv_norm_swa;
    t.dsv41_reduce_splitk_dspark_ctx_kv_3layer = &gfx90a::sybila_dsv41_reduce_splitk_dspark_ctx_kv_3layer;
    t.dspark_markov_step                      = &gfx90a::sybila_dspark_markov_step;
#else
    (void)t;
#endif
}

} // namespace sybila::kernels
