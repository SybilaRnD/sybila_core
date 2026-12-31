#include "kernels/api/kernel_ops.hpp"

// ============================================================================
// Tier 2: RDNA3 / RDNA4 (gfx11xx / gfx12xx, Wave32 / WMMA)
// Automatically inherits 100% of generic/ portable Wave32/64 baseline.
// Add specialized overrides in src/kernels/arch/rdna/hip/ and bind via:
//   SYBILA_BIND_OP(t, gemm, gemm_bf16_small_m, rdna);
// ============================================================================

namespace sybila::kernels {

void register_rdna_ops(OpTable& t) noexcept {
    (void)t;
}

} // namespace sybila::kernels
