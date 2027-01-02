// ============================================================================
// sybila_core (Tier-0 generic): Pure-HIP Wave32+Wave64 Sampling & MTP Kernels
// Zero inline ASM, zero MFMA, STRICT IEEE-754 RNE.
// Implementation unified in kernels/core/detail/sampling_mtp_impl.cuh.
// ============================================================================

#define SYBILA_SAMPLING_DETAIL_NS     sybila_gen_sampling
#define SYBILA_SAMPLING_EXPORT_NS     generic
#define SYBILA_SAMPLING_PUBLISH_FENCE() core::system_fence()
#include "kernels/core/detail/sampling_mtp_impl.cuh"
#undef SYBILA_SAMPLING_PUBLISH_FENCE
#undef SYBILA_SAMPLING_EXPORT_NS
#undef SYBILA_SAMPLING_DETAIL_NS
