#include "kernels/runtime/hsaco_loader.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <sys/stat.h>

#ifdef __linux__
#include <dlfcn.h>
#include <limits.h>
#include <unistd.h>
#endif

namespace sybila::hsaco {

namespace {

bool file_exists(const std::string& path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool dir_has_hsaco(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) return false;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        if (entry.is_regular_file(ec) && entry.path().extension() == ".hsaco") {
            return true;
        }
    }
    return false;
}

std::filesystem::path self_so_dir() {
#ifdef __linux__
    Dl_info info{};
    if (::dladdr(reinterpret_cast<const void*>(&resolve_hsaco_dir), &info) != 0 && info.dli_fname) {
        std::error_code ec;
        auto p = std::filesystem::canonical(info.dli_fname, ec);
        if (!ec) return p.parent_path();
        return std::filesystem::path(info.dli_fname).parent_path();
    }
#endif
    return {};
}

std::filesystem::path self_exe_dir() {
#ifdef __linux__
    char buf[PATH_MAX];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return std::filesystem::path(buf).parent_path();
    }
#endif
    return {};
}

} // namespace

std::string resolve_hsaco_dir(const std::string& arch_name,
                              const std::string& explicit_opt_dir) {
    std::vector<std::filesystem::path> candidates;

    auto push_with_arch = [&](const std::filesystem::path& base) {
        if (base.empty()) return;
        if (!arch_name.empty()) {
            candidates.push_back(base / arch_name);
            candidates.push_back(base / "hsaco" / arch_name);
        }
        candidates.push_back(base);
    };

    if (!explicit_opt_dir.empty()) {
        push_with_arch(std::filesystem::path(explicit_opt_dir));
    }
    if (const char* env = std::getenv("SYBILA_HSACO_DIR"); env && env[0] != '\0') {
        push_with_arch(std::filesystem::path(env));
    }

    const auto so_dir = self_so_dir();
    if (!so_dir.empty() && !arch_name.empty()) {
        candidates.push_back(so_dir / "hsaco" / arch_name);
    }
    const auto exe_dir = self_exe_dir();
    if (!exe_dir.empty() && !arch_name.empty()) {
        candidates.push_back(exe_dir / "hsaco" / arch_name);
    }
    if (!arch_name.empty()) {
        candidates.push_back(std::filesystem::path("hsaco") / arch_name);
    }

    for (const auto& c : candidates) {
        if (dir_has_hsaco(c)) {
            std::error_code ec;
            auto canon = std::filesystem::canonical(c, ec);
            return ec ? c.string() : canon.string();
        }
    }
    return {};
}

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

size_t HsacoRegistry::load_all_in_dir(const std::string& dir) {
    if (dir.empty()) return 0;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) return 0;
    std::vector<std::string> stems;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        if (entry.is_regular_file(ec) && entry.path().extension() == ".hsaco") {
            stems.push_back(entry.path().stem().string());
        }
    }
    std::sort(stems.begin(), stems.end());
    return load_many(dir, stems);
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
