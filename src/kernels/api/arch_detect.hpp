#pragma once

#include <cstdint>
#include <string_view>

namespace sybila::kernels {

// ============================================================================
// 3-Tier Multi-Rack GPU Architecture Classification & Runtime Backend Selection
//   Tier 0: generic (100% portable pure HIP, Wave32+64, any GPU incl. MI100/RDNA)
//   Tier 1: cdna    (proto-CDNA Wave64+MFMA baseline for ALL CDNA2/3/4/5+ GPUs)
//   Tier 2: gfx90a / gfx942 / gfx950 / rdna (chip-specific overrides)
// ============================================================================

enum class ArchId : uint8_t {
    kGeneric = 0, // Tier 0: 100% portable pure-HIP baseline (any AMDGPU)
    kCdna    = 1, // Tier 1: Common proto-CDNA Wave64 + MFMA baseline (CDNA2/3/4/5+)
    kGfx90a  = 2, // Tier 2: MI250 / MI250X (CDNA2, inherits cdna -> generic)
    kGfx942  = 3, // Tier 2: MI300X / MI325X (CDNA3, inherits cdna -> generic)
    kGfx950  = 4, // Tier 2: MI350 / MI355X (CDNA4, inherits cdna -> generic)
    kRdna    = 5, // Tier 2: RDNA3 / RDNA4 (gfx11xx / gfx12xx, Wave32)
};

enum class BackendMode : uint8_t {
    kAuto    = 0, // Detect current device ArchId -> 3-tier fallback chain
    kGeneric = 1, // Force Tier 0 portable generic/ baseline (live A/B oracle)
    kCdna    = 2, // Force Tier 1 common proto-CDNA Wave64+MFMA baseline
    kGfx90a  = 3, // Force Tier 2 gfx90a
    kGfx942  = 4, // Force Tier 2 gfx942
    kGfx950  = 5, // Force Tier 2 gfx950
    kRdna    = 6, // Force Tier 2 rdna
};

// Map hipDeviceProp_t::gcnArchName (e.g. "gfx90a:sramecc+:xnack-") -> ArchId.
ArchId arch_from_gcn_name(std::string_view gcn_arch_name) noexcept;

// Canonical lowercase arch name ("generic", "cdna", "gfx90a", "gfx942", "gfx950", "rdna").
const char* arch_id_name(ArchId id) noexcept;

// Parse CLI / env string ("auto", "generic", "cdna", "gfx90a", "gfx942", "gfx950", "rdna", aliases).
bool parse_backend_mode(std::string_view text, BackendMode& out) noexcept;

// Query current HIP device (via hipGetDevice + hipGetDeviceProperties) -> ArchId.
// Returns kGeneric safely when no GPU is initialized or on error.
ArchId detect_current_device_arch() noexcept;

// True if this build of libsybila_kernels.so compiled in the given arch tier.
bool is_arch_compiled(ArchId id) noexcept;

} // namespace sybila::kernels
