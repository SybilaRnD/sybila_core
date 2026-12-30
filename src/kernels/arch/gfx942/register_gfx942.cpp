#include "kernels/api/kernel_ops.hpp"

// ============================================================================
// MI300X / MI325X (CDNA3: native FP8 MFMA, 8x XCD)
// Inherits 100% of generic/ baseline automatically; add specialized overrides
// in src/kernels/arch/gfx942/hip/ and bind them here one kernel at a time.
// ============================================================================

namespace sybila::kernels {

void register_gfx942_ops(OpTable& t) noexcept {
    (void)t;
}

} // namespace sybila::kernels
