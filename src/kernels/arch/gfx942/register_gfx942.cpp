#include "kernels/api/kernel_ops.hpp"

// ============================================================================
// Tier 2: MI300X / MI325X (CDNA3 / gfx942: native FP8 MFMA, 8x XCD)
// Automatically inherits 100% of generic/ -> arch/cdna/ baseline.
// Add specialized overrides in src/kernels/arch/gfx942/hip/ and bind via:
//   SYBILA_BIND_OP(t, gemm, gemm_mxfp8_small_m, gfx942);
// ============================================================================

namespace sybila::kernels {

void register_gfx942_ops(OpTable& t) noexcept {
    (void)t;
}

} // namespace sybila::kernels
