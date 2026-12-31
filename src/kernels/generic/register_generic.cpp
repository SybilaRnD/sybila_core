#include "kernels/api/kernel_ops.hpp"

// ============================================================================
// Tier 0: Portable Generic Pure-HIP Baseline (100% of all 11 domains)
// ============================================================================

namespace sybila::kernels {

void register_generic_ops(OpTable& t) noexcept {
    SYBILA_OPS_ALL(SYBILA_BIND_GENERIC_OP)
}

} // namespace sybila::kernels
