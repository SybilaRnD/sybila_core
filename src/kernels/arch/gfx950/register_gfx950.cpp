#include "kernels/api/kernel_ops.hpp"

// ============================================================================
// MI350 / MI355X (CDNA4: native MXFP4/MXFP8 MFMA)
// Inherits 100% of generic/ baseline automatically; add specialized overrides
// in src/kernels/arch/gfx950/hip/ and bind them here one kernel at a time.
// ============================================================================

namespace sybila::kernels {

void register_gfx950_ops(OpTable& t) noexcept {
    (void)t;
}

} // namespace sybila::kernels
