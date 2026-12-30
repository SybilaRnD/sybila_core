// ============================================================================
// sybila_core: Early ROCm / HIP Environment Constructor (.init_array[0])
//
// Linked directly into libsybila_kernels.so at priority 101 so ld.so runs this
// BEFORE any default-priority __hip_module_ctor (__hipRegisterFatBinary ->
// libamdhip64 Flag::init()). Guarantees eager kernel loading (zero lazy-load
// stalls inside HIPGraph capture) and 8 hardware queues unless explicitly
// overridden in the caller's environment.
// ============================================================================

#include <cstdlib>

#ifdef __linux__
extern "C" {

__attribute__((constructor(101), used))
static void sybila_kernels_early_rocm_env() {
    ::setenv("HIP_ENABLE_DEFERRED_LOADING", "0", 0);
    ::setenv("GPU_MAX_HW_QUEUES", "8", 0);
}

} // extern "C"
#endif
