#pragma once

#include <cstdint>
#include <string_view>

namespace sybila::kernels {

// ============================================================================
// Multi-Rack GPU Architecture Classification & Runtime Backend Selection
// ============================================================================

enum class ArchId : uint8_t {
    kGeneric = 0, // 100% portable pure-HIP baseline (any AMDGPU)
    kGfx90a  = 1, // MI250 / MI250X (CDNA2)
    kGfx942  = 2, // MI300X / MI325X (CDNA3)
    kGfx950  = 3, // MI350 / MI355X (CDNA4)
    kRdna    = 4, // RDNA3 / RDNA4 (gfx11xx / gfx12xx, Wave32)
};

enum class BackendMode : uint8_t {
    kAuto    = 0, // Detect current device ArchId -> overlay arch overrides onto generic
    kGeneric = 1, // Force 100% portable generic/ baseline (live A/B & bit-exact oracle!)
    kGfx90a  = 2, // Force gfx90a overrides
    kGfx942  = 3, // Force gfx942 overrides
    kGfx950  = 4, // Force gfx950 overrides
    kRdna    = 5, // Force rdna overrides
};

// Map hipDeviceProp_t::gcnArchName (e.g. "gfx90a:sramecc+:xnack-") -> ArchId.
ArchId arch_from_gcn_name(std::string_view gcn_arch_name) noexcept;

// Canonical lowercase arch name ("generic", "gfx90a", "gfx942", "gfx950", "rdna").
const char* arch_id_name(ArchId id) noexcept;

// Parse CLI / env string ("auto", "generic", "gfx90a", "gfx942", "gfx950", "rdna", "mi250", "mi300x", "mi350x").
bool parse_backend_mode(std::string_view text, BackendMode& out) noexcept;

// Query current HIP device (via hipGetDevice + hipGetDeviceProperties) -> ArchId.
// Returns kGeneric safely when no GPU is initialized or on error.
ArchId detect_current_device_arch() noexcept;

// True if this build of libsybila_kernels.so compiled in the arch-specific override module.
bool is_arch_compiled(ArchId id) noexcept;

} // namespace sybila::kernels
