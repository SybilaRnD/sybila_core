#include "kernels/api/kernel_ops.hpp"

// ============================================================================
// Tier 2: MI350 / MI355X (CDNA4 / gfx950: native MXFP4/MXFP8 scaled MFMA)
// Automatically inherits 100% of generic/ -> arch/cdna/ baseline.
// Add specialized overrides in src/kernels/arch/gfx950/hip/ and bind via:
//   SYBILA_BIND_OP(t, moe, moe_mxfp4_w1, gfx950);
// ============================================================================

namespace sybila::kernels {

void register_gfx950_ops(OpTable& t) noexcept {
    (void)t;
}

} // namespace sybila::kernels
