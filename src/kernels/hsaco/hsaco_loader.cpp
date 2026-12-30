#include "kernels/hsaco/hsaco_loader.hpp"

#include <cstdio>
#include <sys/stat.h>

namespace sybila::hsaco {

namespace {

bool file_exists(const std::string& path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

} // namespace

HsacoRegistry::~HsacoRegistry() {
    unload_all();
}

bool HsacoRegistry::load_one(const std::string& dir, const std::string& stem, const std::string& symbol_name) {
    if (entries_.find(stem) != entries_.end()) return true;

    std::string path = dir;
    if (!path.empty() && path.back() != '/') path.push_back('/');
    path += stem;
    path += ".hsaco";
    if (!file_exists(path)) return false;

    hipModule_t mod = nullptr;
    hipError_t err = hipModuleLoad(&mod, path.c_str());
    if (err != hipSuccess || mod == nullptr) {
        std::fprintf(stderr, "[sybila::hsaco] hipModuleLoad(%s) failed: %s\n",
                     path.c_str(), hipGetErrorString(err));
        return false;
    }

    const std::string& sym = symbol_name.empty() ? stem : symbol_name;
    hipFunction_t fn = nullptr;
    err = hipModuleGetFunction(&fn, mod, sym.c_str());
    if (err != hipSuccess || fn == nullptr) {
        std::fprintf(stderr, "[sybila::hsaco] hipModuleGetFunction(%s, %s) failed: %s\n",
                     path.c_str(), sym.c_str(), hipGetErrorString(err));
        (void)hipModuleUnload(mod);
        return false;
    }

    entries_.emplace(stem, LoadedHsaco{mod, fn});
    return true;
}

size_t HsacoRegistry::load_many(const std::string& dir, const std::vector<std::string>& stems) {
    size_t loaded = 0;
    for (const auto& s : stems) {
        if (load_one(dir, s)) ++loaded;
    }
    return loaded;
}

hipFunction_t HsacoRegistry::get(const std::string& stem) const noexcept {
    auto it = entries_.find(stem);
    return (it != entries_.end()) ? it->second.function : nullptr;
}

void HsacoRegistry::unload_all() {
    for (auto& kv : entries_) {
        if (kv.second.module != nullptr) {
            (void)hipModuleUnload(kv.second.module);
            kv.second.module   = nullptr;
            kv.second.function = nullptr;
        }
    }
    entries_.clear();
}

} // namespace sybila::hsaco
