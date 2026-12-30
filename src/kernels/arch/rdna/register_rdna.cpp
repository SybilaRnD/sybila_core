#include "kernels/api/kernel_ops.hpp"

// ============================================================================
// RDNA3 / RDNA4 (gfx11xx / gfx12xx, Wave32 / WMMA)
// Inherits 100% of generic/ baseline automatically; add specialized overrides
// in src/kernels/arch/rdna/hip/ and bind them here one kernel at a time.
// ============================================================================

namespace sybila::kernels {

void register_rdna_ops(OpTable& t) noexcept {
    (void)t;
}

} // namespace sybila::kernels
