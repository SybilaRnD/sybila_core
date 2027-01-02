// ============================================================================
// sybila_core (Tier-1 cdna): CDNA Wave64 Sampling & MTP Kernels
// Compiled with -mllvm --amdgpu-kernarg-preload-count=16 + per-wave vmcnt(0)
// drain before __syncthreads() ahead of system-scope ring publish (Audit Q1).
// Implementation unified in kernels/core/detail/sampling_mtp_impl.cuh.
// ============================================================================

#define SYBILA_SAMPLING_DETAIL_NS     sybila_cdna_sampling
#define SYBILA_SAMPLING_EXPORT_NS     cdna
#define SYBILA_CDNA_SAMPLING          1
#define SYBILA_SAMPLING_PUBLISH_FENCE() asm volatile("s_waitcnt vmcnt(0)" ::: "memory")
#include "kernels/core/detail/sampling_mtp_impl.cuh"
#undef SYBILA_SAMPLING_PUBLISH_FENCE
#undef SYBILA_CDNA_SAMPLING
#undef SYBILA_SAMPLING_EXPORT_NS
#undef SYBILA_SAMPLING_DETAIL_NS
