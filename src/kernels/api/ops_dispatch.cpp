#include "kernels/api/kernel_ops.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace sybila::kernels {

namespace {

constexpr size_t kNumArchSlots = 6;

OpTable                     g_tables[kNumArchSlots]{};
std::atomic<const OpTable*> g_active_table{nullptr};
std::atomic<ArchId>         g_active_arch{ArchId::kGeneric};
std::atomic<ArchId>         g_detected_arch{ArchId::kGeneric};
std::once_flag              g_init_once;

size_t arch_index(ArchId id) noexcept {
    const size_t idx = static_cast<size_t>(id);
    return (idx < kNumArchSlots) ? idx : 0u;
}

bool is_cdna_family(ArchId id) noexcept {
    return id == ArchId::kCdna || id == ArchId::kGfx90a || id == ArchId::kGfx942 || id == ArchId::kGfx950;
}

ArchId resolve_arch_for_mode(BackendMode mode, ArchId detected) noexcept {
    ArchId target = ArchId::kGeneric;
    switch (mode) {
        case BackendMode::kAuto:    target = detected; break;
        case BackendMode::kGeneric: target = ArchId::kGeneric; break;
        case BackendMode::kCdna:    target = ArchId::kCdna; break;
        case BackendMode::kGfx90a:  target = ArchId::kGfx90a; break;
        case BackendMode::kGfx942:  target = ArchId::kGfx942; break;
        case BackendMode::kGfx950:  target = ArchId::kGfx950; break;
        case BackendMode::kRdna:    target = ArchId::kRdna; break;
    }
    if (is_arch_compiled(target)) return target;
    // Graceful 3-tier fallback: chip -> proto-CDNA -> generic
    if (is_cdna_family(target) && is_arch_compiled(ArchId::kCdna)) {
        return ArchId::kCdna;
    }
    return ArchId::kGeneric;
}

void init_all_tables_once() noexcept {
    // Tier 0: populate 100% of every table from portable generic/
    for (size_t i = 0; i < kNumArchSlots; ++i) {
        register_generic_ops(g_tables[i]);
    }
    // Tier 1: overlay proto-CDNA onto cdna + all CDNA chip tables
    register_cdna_ops(g_tables[arch_index(ArchId::kCdna)]);
    register_cdna_ops(g_tables[arch_index(ArchId::kGfx90a)]);
    register_cdna_ops(g_tables[arch_index(ArchId::kGfx942)]);
    register_cdna_ops(g_tables[arch_index(ArchId::kGfx950)]);
    // Tier 2: overlay chip-specific accelerators
    register_gfx90a_ops(g_tables[arch_index(ArchId::kGfx90a)]);
    register_gfx942_ops(g_tables[arch_index(ArchId::kGfx942)]);
    register_gfx950_ops(g_tables[arch_index(ArchId::kGfx950)]);
    register_rdna_ops(g_tables[arch_index(ArchId::kRdna)]);

    // Fail-fast completeness guard: every slot in every arch table must be non-null
    for (size_t i = 0; i < kNumArchSlots; ++i) {
        if (!validate_op_table(g_tables[i], arch_id_name(static_cast<ArchId>(i)))) {
            std::abort();
        }
    }

    const ArchId detected = detect_current_device_arch();
    g_detected_arch.store(detected, std::memory_order_relaxed);

    BackendMode mode = BackendMode::kAuto;
    if (const char* env = std::getenv("SYBILA_KERNEL_BACKEND"); env && env[0] != '\0') {
        BackendMode parsed = BackendMode::kAuto;
        if (parse_backend_mode(env, parsed)) {
            mode = parsed;
        } else {
            std::fprintf(stderr, "[sybila::kernels] WARNING: Ignoring unknown SYBILA_KERNEL_BACKEND='%s'; using auto\n", env);
        }
    }

    const ArchId chosen = resolve_arch_for_mode(mode, detected);
    g_active_arch.store(chosen, std::memory_order_relaxed);
    g_active_table.store(&g_tables[arch_index(chosen)], std::memory_order_release);
}

inline void ensure_initialized() noexcept {
    if (__builtin_expect(g_active_table.load(std::memory_order_acquire) == nullptr, 0)) {
        std::call_once(g_init_once, init_all_tables_once);
    }
}

} // namespace

bool validate_op_table(const OpTable& t, const char* tag) noexcept {
    bool ok = true;
#define SYBILA_CHECK_SLOT(domain, slot, ret, params, args) \
    if (t.domain.slot == nullptr) { \
        std::fprintf(stderr, "[sybila::kernels] FATAL: backend '%s' missing op %s.%s\n", \
                     tag ? tag : "?", #domain, #slot); \
        ok = false; \
    }
    SYBILA_OPS_ALL(SYBILA_CHECK_SLOT)
#undef SYBILA_CHECK_SLOT
    return ok;
}

const OpTable& active_ops() noexcept {
    ensure_initialized();
    return *g_active_table.load(std::memory_order_acquire);
}

int set_kernel_backend(std::string_view backend_name) noexcept {
    ensure_initialized();
    const ArchId detected = detect_current_device_arch();
    g_detected_arch.store(detected, std::memory_order_relaxed);

    std::string_view effective = backend_name;
    if (effective.empty()) {
        if (const char* env = std::getenv("SYBILA_KERNEL_BACKEND"); env && env[0] != '\0') {
            effective = env;
        } else {
            effective = "auto";
        }
    }

    BackendMode mode = BackendMode::kAuto;
    if (!parse_backend_mode(effective, mode)) {
        return -1;
    }

    if (mode != BackendMode::kAuto && mode != BackendMode::kGeneric) {
        ArchId req = ArchId::kGeneric;
        if (mode == BackendMode::kCdna) req = ArchId::kCdna;
        else if (mode == BackendMode::kGfx90a) req = ArchId::kGfx90a;
        else if (mode == BackendMode::kGfx942) req = ArchId::kGfx942;
        else if (mode == BackendMode::kGfx950) req = ArchId::kGfx950;
        else if (mode == BackendMode::kRdna) req = ArchId::kRdna;
        if (!is_arch_compiled(req)) {
            const ArchId fb = resolve_arch_for_mode(mode, detected);
            std::fprintf(stderr, "[sybila::kernels] WARNING: Backend '%s' not compiled in this build; falling back to '%s'\n",
                         arch_id_name(req), arch_id_name(fb));
            g_active_arch.store(fb, std::memory_order_relaxed);
            g_active_table.store(&g_tables[arch_index(fb)], std::memory_order_release);
            return -1;
        }
    }

    const ArchId chosen = resolve_arch_for_mode(mode, detected);
    g_active_arch.store(chosen, std::memory_order_relaxed);
    g_active_table.store(&g_tables[arch_index(chosen)], std::memory_order_release);
    return 0;
}

const char* active_backend_name() noexcept {
    ensure_initialized();
    return arch_id_name(g_active_arch.load(std::memory_order_relaxed));
}

const char* detected_arch_name() noexcept {
    ensure_initialized();
    return arch_id_name(g_detected_arch.load(std::memory_order_relaxed));
}

ArchId active_backend_arch() noexcept {
    ensure_initialized();
    return g_active_arch.load(std::memory_order_relaxed);
}

ArchId detected_device_arch() noexcept {
    ensure_initialized();
    return g_detected_arch.load(std::memory_order_relaxed);
}

} // namespace sybila::kernels

// ============================================================================
// C ABI Entry Points & Zero-Overhead X-Macro Dispatch Thunks
// ============================================================================

extern "C" {

uint32_t sybila_kernel_abi_version(void) {
    return SYBILA_KERNEL_ABI_VERSION;
}

uint32_t sybila_kernel_op_count(void) {
    return sybila::kernels::kTotalOpCount;
}

int sybila_kernel_set_backend(const char* backend_name) {
    return sybila::kernels::set_kernel_backend(backend_name ? std::string_view(backend_name) : std::string_view());
}

const char* sybila_kernel_active_backend(void) {
    return sybila::kernels::active_backend_name();
}

const char* sybila_kernel_detected_arch(void) {
    return sybila::kernels::detected_arch_name();
}

#define SYBILA_DEFINE_C_DISPATCH(domain, slot, ret, params, args) \
    ret sybila_##slot params {                                    \
        return sybila::kernels::active_ops().domain.slot args;    \
    }

SYBILA_OPS_ALL(SYBILA_DEFINE_C_DISPATCH)

#undef SYBILA_DEFINE_C_DISPATCH

} // extern "C"
