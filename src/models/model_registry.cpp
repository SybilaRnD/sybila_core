// sybila_core Pluggable Model Architecture Factory (src/models/model_registry.cpp)
// Dispatches auto-detected ModelFamily -> zero-overhead IModelArch backend.

#include "sybila/model_if.hpp"
#include "models/nemochonk/nemochonk_arch.hpp"

#include <cstdio>
#include <memory>

#if __has_include("models/qwen4/qwen4_arch.hpp")
#include "models/qwen4/qwen4_arch.hpp"
#define SYBILA_HAS_QWEN4_ARCH 1
#endif

#if __has_include("models/dsv41/dsv41_arch.hpp")
#include "models/dsv41/dsv41_arch.hpp"
#define SYBILA_HAS_DSV41_ARCH 1
#endif

#if __has_include("models/generic/generic_arch.hpp")
#include "models/generic/generic_arch.hpp"
#define SYBILA_HAS_GENERIC_ARCH 1
#endif

namespace sybila {

std::unique_ptr<IModelArch> create_model_arch(ModelFamily family) {
    switch (family) {
        case ModelFamily::kNemoChonk:
            return std::make_unique<NemoChonkArch>();
#ifdef SYBILA_HAS_QWEN4_ARCH
        case ModelFamily::kQwen4:
            return std::make_unique<Qwen4Arch>();
#endif
#ifdef SYBILA_HAS_DSV41_ARCH
        case ModelFamily::kDsv41:
            return std::make_unique<Dsv41Arch>();
#endif
#ifdef SYBILA_HAS_GENERIC_ARCH
        case ModelFamily::kGeneric:
            return std::make_unique<GenericTransformerArch>();
#endif
        default:
            std::fprintf(stderr, "[sybila][registry] Unsupported or unlinked ModelFamily=%d (%s)\n",
                         static_cast<int>(family), model_family_name(family));
            return nullptr;
    }
}

} // namespace sybila
