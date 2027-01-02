#pragma once

// ============================================================================
// sybila_core: Domain-Grouped 3-Tier Runtime Kernel Dispatch Table (OpTable)
//
//   Tier 0: generic/  (100% portable pure HIP, Wave32+64, any GPU)
//   Tier 1: arch/cdna (proto-CDNA Wave64+MFMA baseline for CDNA2/3/4/5+)
//   Tier 2: arch/{gfx90a,gfx942,gfx950,rdna} (chip-specific overrides)
//
// Single-source-of-truth op definitions: `include/sybila/detail/ops_registry.def`.
// Adding a new op requires ONE entry in `ops_registry.def` — OpTable fields,
// backend namespace declarations, C ABI entry points, dispatch thunks, and
// startup completeness checks are all generated automatically.
// ============================================================================

#include "sybila/ops.h"
#include "kernels/api/arch_detect.hpp"

#include <cstdint>
#include <string_view>

namespace sybila::kernels {

#define SYBILA_OPTABLE_FIELD(domain, slot, ret, params, args) \
    ret (*slot) params = nullptr;

struct OpTable {
    struct CommOps     { SYBILA_OPS_COMM(SYBILA_OPTABLE_FIELD)     } comm;
    struct GemmOps     { SYBILA_OPS_GEMM(SYBILA_OPTABLE_FIELD)     } gemm;
    struct MoeOps      { SYBILA_OPS_MOE(SYBILA_OPTABLE_FIELD)      } moe;
    struct NormOps     { SYBILA_OPS_NORM(SYBILA_OPTABLE_FIELD)     } norm;
    struct SamplingOps { SYBILA_OPS_SAMPLING(SYBILA_OPTABLE_FIELD) } sampling;
    struct GdpOps      { SYBILA_OPS_GDP(SYBILA_OPTABLE_FIELD)      } gdp;
    struct DsaOps      { SYBILA_OPS_DSA(SYBILA_OPTABLE_FIELD)      } dsa;
    struct GdnOps      { SYBILA_OPS_GDN(SYBILA_OPTABLE_FIELD)      } gdn;
    struct QsaOps      { SYBILA_OPS_QSA(SYBILA_OPTABLE_FIELD)      } qsa;
    struct MlaOps      { SYBILA_OPS_MLA(SYBILA_OPTABLE_FIELD)      } mla;
    struct VisionOps   { SYBILA_OPS_VISION(SYBILA_OPTABLE_FIELD)   } vision;
    struct StdOps      { SYBILA_OPS_STD(SYBILA_OPTABLE_FIELD)      } std;
    struct LoraOps     { SYBILA_OPS_LORA(SYBILA_OPTABLE_FIELD)     } lora;
};

#undef SYBILA_OPTABLE_FIELD

#define SYBILA_COUNT_OP(domain, slot, ret, params, args) + 1u
inline constexpr uint32_t kTotalOpCount = 0u SYBILA_OPS_ALL(SYBILA_COUNT_OP);
#undef SYBILA_COUNT_OP

const OpTable& active_ops() noexcept;
bool           validate_op_table(const OpTable& t, const char* tag) noexcept;

int         set_kernel_backend(std::string_view backend_name) noexcept;
const char* active_backend_name() noexcept;
const char* detected_arch_name() noexcept;
ArchId      active_backend_arch() noexcept;
ArchId      detected_device_arch() noexcept;

using ArchWarmupFn = void (*)() noexcept;
void set_arch_warmup_hook(ArchId id, ArchWarmupFn fn) noexcept;
void warmup_current_device() noexcept;

// 3-tier registration hooks: generic -> cdna -> chip-specific
void register_generic_ops(OpTable& table) noexcept;
void register_cdna_ops(OpTable& table) noexcept;
void register_gfx90a_ops(OpTable& table) noexcept;
void register_gfx942_ops(OpTable& table) noexcept;
void register_gfx950_ops(OpTable& table) noexcept;
void register_rdna_ops(OpTable& table) noexcept;

// Registration helpers for backend register_*.cpp files
#define SYBILA_BIND_OP(table, domain, slot, ns) \
    ((table).domain.slot = &ns::sybila_##slot)

#define SYBILA_BIND_GENERIC_OP(domain, slot, ret, params, args) \
    t.domain.slot = &generic::sybila_##slot;

#define SYBILA_BIND_CDNA_OP(domain, slot, ret, params, args) \
    t.domain.slot = &cdna::sybila_##slot;

// Auto-generated backend forward declarations (linker only resolves ops bound in register_*.cpp!)
#define SYBILA_DECL_NS_OP(domain, slot, ret, params, args) \
    ret sybila_##slot params;

namespace generic { SYBILA_OPS_ALL(SYBILA_DECL_NS_OP) }
namespace cdna    { SYBILA_OPS_ALL(SYBILA_DECL_NS_OP) }
namespace gfx90a  { SYBILA_OPS_ALL(SYBILA_DECL_NS_OP) }
namespace gfx942  { SYBILA_OPS_ALL(SYBILA_DECL_NS_OP) }
namespace gfx950  { SYBILA_OPS_ALL(SYBILA_DECL_NS_OP) }
namespace rdna    { SYBILA_OPS_ALL(SYBILA_DECL_NS_OP) }

#undef SYBILA_DECL_NS_OP

} // namespace sybila::kernels
