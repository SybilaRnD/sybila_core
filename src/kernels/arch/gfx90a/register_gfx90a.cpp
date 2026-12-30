#include "kernels/api/kernel_ops.hpp"

// ============================================================================
// Tier 2: MI250 / MI250X (CDNA2 / gfx90a) Chip-Specific Overrides
// Automatically inherits 100% of generic/ -> arch/cdna/ (all 14 MFMA/Wave64
// turbo TUs) plus the 118 gfx90a AMDGCN .s -> .hsaco microkernels!
// Add only gfx90a-exclusive HIP overrides here when diverging from arch/cdna/.
// ============================================================================

namespace sybila::kernels {

void register_gfx90a_ops(OpTable& t) noexcept {
    (void)t;
}

} // namespace sybila::kernels
