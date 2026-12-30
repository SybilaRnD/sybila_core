#include "kernels/api/arch_detect.hpp"

#include <cctype>
#include <string>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace sybila::kernels {

namespace {

std::string to_lower_trim(std::string_view sv) {
    size_t b = 0;
    size_t e = sv.size();
    while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    std::string out;
    out.reserve(e - b);
    for (size_t i = b; i < e; ++i) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(sv[i]))));
    }
    return out;
}

} // namespace

ArchId arch_from_gcn_name(std::string_view gcn_arch_name) noexcept {
    const std::string s = to_lower_trim(gcn_arch_name);
    const size_t colon = s.find(':');
    const std::string base = (colon == std::string::npos) ? s : s.substr(0, colon);

    if (base == "gfx90a") return ArchId::kGfx90a;
    if (base == "gfx942" || base == "gfx941" || base == "gfx940") return ArchId::kGfx942;
    if (base == "gfx950") return ArchId::kGfx950;
    // CDNA1 (MI100 gfx908) lacks bf16_1k MFMA -> use portable generic/ baseline cleanly.
    if (base == "gfx908" || base == "gfx906" || base == "gfx900") return ArchId::kGeneric;
    // Any future CDNA generation (e.g. gfx95x, gfx96x, gfx97x) -> common proto-CDNA tier!
    if (base.size() >= 6 && base.rfind("gfx9", 0) == 0) return ArchId::kCdna;
    if (base.rfind("gfx11", 0) == 0 || base.rfind("gfx12", 0) == 0) return ArchId::kRdna;
    return ArchId::kGeneric;
}

const char* arch_id_name(ArchId id) noexcept {
    switch (id) {
        case ArchId::kGeneric: return "generic";
        case ArchId::kCdna:    return "cdna";
        case ArchId::kGfx90a:  return "gfx90a";
        case ArchId::kGfx942:  return "gfx942";
        case ArchId::kGfx950:  return "gfx950";
        case ArchId::kRdna:    return "rdna";
    }
    return "generic";
}

bool parse_backend_mode(std::string_view text, BackendMode& out) noexcept {
    const std::string s = to_lower_trim(text);
    if (s.empty() || s == "auto") {
        out = BackendMode::kAuto;
        return true;
    }
    if (s == "generic" || s == "portable" || s == "ref") {
        out = BackendMode::kGeneric;
        return true;
    }
    if (s == "cdna" || s == "proto-cdna" || s == "proto_cdna") {
        out = BackendMode::kCdna;
        return true;
    }
    if (s == "gfx90a" || s == "cdna2" || s == "mi250" || s == "mi250x" || s == "mi210") {
        out = BackendMode::kGfx90a;
        return true;
    }
    if (s == "gfx942" || s == "cdna3" || s == "mi300" || s == "mi300x" || s == "mi325x") {
        out = BackendMode::kGfx942;
        return true;
    }
    if (s == "gfx950" || s == "cdna4" || s == "mi350" || s == "mi350x" || s == "mi355x") {
        out = BackendMode::kGfx950;
        return true;
    }
    if (s == "rdna" || s == "rdna3" || s == "rdna4" ||
        s.rfind("gfx11", 0) == 0 || s.rfind("gfx12", 0) == 0) {
        out = BackendMode::kRdna;
        return true;
    }
    return false;
}

ArchId detect_current_device_arch() noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        dev = 0;
        (void)hipGetLastError();
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
        (void)hipGetLastError();
        return ArchId::kGeneric;
    }
    return arch_from_gcn_name(prop.gcnArchName);
#else
    return ArchId::kGeneric;
#endif
}

bool is_arch_compiled(ArchId id) noexcept {
    switch (id) {
        case ArchId::kGeneric:
            return true;
        case ArchId::kCdna:
#ifdef SYBILA_ENABLE_ARCH_CDNA
            return true;
#else
            return false;
#endif
        case ArchId::kGfx90a:
#ifdef SYBILA_ENABLE_ARCH_GFX90A
            return true;
#else
            return false;
#endif
        case ArchId::kGfx942:
#ifdef SYBILA_ENABLE_ARCH_GFX942
            return true;
#else
            return false;
#endif
        case ArchId::kGfx950:
#ifdef SYBILA_ENABLE_ARCH_GFX950
            return true;
#else
            return false;
#endif
        case ArchId::kRdna:
#ifdef SYBILA_ENABLE_ARCH_RDNA
            return true;
#else
            return false;
#endif
    }
    return false;
}

} // namespace sybila::kernels
