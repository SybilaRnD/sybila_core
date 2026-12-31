#include "sybila/vision.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <utility>

#ifdef __linux__
#include <dlfcn.h>
#include <sys/stat.h>
#endif

// Embed Google Wuffs v0.4 ONCE in vision_cache.cpp (compile-time memory-safe, zero-UB
// image decoding for PNG, JPEG, GIF, BMP & WebP — zero external image libraries!).
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#pragma GCC diagnostic ignored "-Wextra"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#endif
#define WUFFS_IMPLEMENTATION
#define WUFFS_CONFIG__STATIC_FUNCTIONS
#define WUFFS_CONFIG__MODULES
#define WUFFS_CONFIG__MODULE__BASE
#define WUFFS_CONFIG__MODULE__AUX__BASE
#define WUFFS_CONFIG__MODULE__AUX__IMAGE
#define WUFFS_CONFIG__MODULE__ADLER32
#define WUFFS_CONFIG__MODULE__CRC32
#define WUFFS_CONFIG__MODULE__DEFLATE
#define WUFFS_CONFIG__MODULE__ZLIB
#define WUFFS_CONFIG__MODULE__LZW
#define WUFFS_CONFIG__MODULE__VP8
#define WUFFS_CONFIG__MODULE__PNG
#define WUFFS_CONFIG__MODULE__JPEG
#define WUFFS_CONFIG__MODULE__GIF
#define WUFFS_CONFIG__MODULE__BMP
#define WUFFS_CONFIG__MODULE__WEBP
#include "wuffs-v0.4.c"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace sybila {

namespace {

inline bool starts_with_icase(std::string_view s, const char* prefix) {
    const size_t n = std::strlen(prefix);
    if (s.size() < n) return false;
    for (size_t i = 0; i < n; ++i) {
        if (std::tolower(static_cast<unsigned char>(s[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

inline bool contains_icase(std::string_view s, const char* needle) {
    const size_t nlen = std::strlen(needle);
    if (nlen == 0 || s.size() < nlen) return false;
    for (size_t i = 0; i + nlen <= s.size(); ++i) {
        bool ok = true;
        for (size_t j = 0; j < nlen; ++j) {
            if (std::tolower(static_cast<unsigned char>(s[i + j])) !=
                std::tolower(static_cast<unsigned char>(needle[j]))) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

inline bool b64_decode_rfc4648(std::string_view in, std::vector<uint8_t>& out, std::string* err) {
    static constexpr std::array<int8_t, 256> kDec = []() {
        std::array<int8_t, 256> t{};
        for (int i = 0; i < 256; ++i) t[i] = -1;
        for (int c = 'A'; c <= 'Z'; ++c) t[c] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[c] = static_cast<int8_t>(26 + c - 'a');
        for (int c = '0'; c <= '9'; ++c) t[c] = static_cast<int8_t>(52 + c - '0');
        t[static_cast<unsigned char>('+')] = 62;
        t[static_cast<unsigned char>('/')] = 63;
        t[static_cast<unsigned char>('-')] = 62;
        t[static_cast<unsigned char>('_')] = 63;
        t[static_cast<unsigned char>('=')] = -2;
        return t;
    }();
    out.clear();
    const size_t est = (in.size() / 4u) * 3u + 4u;
    out.reserve(std::min<size_t>(est, kVisionMaxRawImageBytes + 4u));
    uint32_t acc = 0;
    int bits = 0;
    bool seen_pad = false;
    for (char ch : in) {
        unsigned char uc = static_cast<unsigned char>(ch);
        if (std::isspace(uc)) continue;
        int8_t v = kDec[uc];
        if (v == -2) { seen_pad = true; continue; }
        if (seen_pad || v < 0) {
            out.clear();
            if (err) *err = "Invalid base64 payload in image URI";
            return false;
        }
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
            if (out.size() > kVisionMaxRawImageBytes) {
                out.clear();
                if (err) *err = "Decoded image exceeds 128 MiB limit";
                return false;
            }
        }
    }
    if (out.empty()) {
        if (err) *err = "Empty base64 image payload";
        return false;
    }
    return true;
}

inline double cubic_keys_m075(double x) {
    constexpr double a = -0.75;
    x = std::fabs(x);
    if (x <= 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0)  return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    return 0.0;
}

inline double cubic_keys_m05(double x) {
    x = std::fabs(x);
    if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
    if (x < 2.0) return (((-0.5 * x + 2.5) * x) - 4.0) * x + 2.0;
    return 0.0;
}

class SybilaWuffsImageCallbacks final : public wuffs_aux::DecodeImageCallbacks {
public:
    wuffs_base__pixel_format SelectPixfmt(const wuffs_base__image_config&) override {
        return wuffs_base__make_pixel_format(WUFFS_BASE__PIXEL_FORMAT__RGBA_NONPREMUL);
    }

    AllocPixbufResult AllocPixbuf(const wuffs_base__image_config& image_config,
                                  bool allow_uninitialized_memory) override {
        const uint32_t w = image_config.pixcfg.width();
        const uint32_t h = image_config.pixcfg.height();
        if (w == 0 || h == 0 ||
            w > static_cast<uint32_t>(kVisionMaxImageDim) ||
            h > static_cast<uint32_t>(kVisionMaxImageDim) ||
            static_cast<uint64_t>(w) * static_cast<uint64_t>(h) >
                static_cast<uint64_t>(kVisionMaxImagePixelsCap)) {
            return AllocPixbufResult("Image dimensions exceed 16384 / 64M pixel safety limit");
        }
        return wuffs_aux::DecodeImageCallbacks::AllocPixbuf(image_config, allow_uninitialized_memory);
    }

    AllocWorkbufResult AllocWorkbuf(wuffs_base__range_ii_u64 len_range,
                                    bool allow_uninitialized_memory) override {
        if (len_range.min_incl > static_cast<uint64_t>(kVisionMaxRawImageBytes)) {
            return AllocWorkbufResult("Image decoder workbuf exceeds 128 MiB safety limit");
        }
        constexpr uint64_t kPreferredWorkbufCap = 16ULL * 1024ULL * 1024ULL;
        const uint64_t alloc_len = std::min<uint64_t>(
            len_range.max_incl, std::max<uint64_t>(len_range.min_incl, kPreferredWorkbufCap));
        if (alloc_len == 0) {
            return AllocWorkbufResult(wuffs_aux::MemOwner(nullptr, &std::free),
                                      wuffs_base__empty_slice_u8());
        }
        void* ptr = allow_uninitialized_memory
            ? std::malloc(static_cast<size_t>(alloc_len))
            : std::calloc(1, static_cast<size_t>(alloc_len));
        if (!ptr) {
            return AllocWorkbufResult(wuffs_aux::DecodeImage_OutOfMemory);
        }
        return AllocWorkbufResult(
            wuffs_aux::MemOwner(ptr, &std::free),
            wuffs_base__make_slice_u8(static_cast<uint8_t*>(ptr), static_cast<size_t>(alloc_len)));
    }
};

struct Resample1DPlan {
    std::vector<int> start, count, weight_off;
    std::vector<float> weights;
};

Resample1DPlan build_pil_bicubic_plan(int src_len, int dst_len) {
    Resample1DPlan plan;
    if (src_len <= 0 || dst_len <= 0) return plan;
    plan.start.resize(static_cast<size_t>(dst_len));
    plan.count.resize(static_cast<size_t>(dst_len));
    plan.weight_off.resize(static_cast<size_t>(dst_len));
    const double scale = static_cast<double>(src_len) / static_cast<double>(dst_len);
    const double filter_scale = (scale > 1.0) ? scale : 1.0;
    const double support = 2.0 * filter_scale;
    const double inv_scale = 1.0 / filter_scale;
    const double est_w = static_cast<double>(dst_len) * (std::ceil(2.0 * support) + 2.0);
    if (est_w > 0.0 && est_w <= 64.0 * 1024.0 * 1024.0) {
        plan.weights.reserve(static_cast<size_t>(est_w));
    }

    std::vector<double> tmp_w;
    for (int dst_i = 0; dst_i < dst_len; ++dst_i) {
        const double center = (static_cast<double>(dst_i) + 0.5) * scale;
        int xmin = std::max(0, static_cast<int>(std::floor(center - support + 0.5)));
        int xmax = std::min(src_len - 1, static_cast<int>(std::ceil(center + support - 0.5)));
        if (xmax < xmin) {
            xmin = std::clamp(static_cast<int>(std::floor(center)), 0, src_len - 1);
            xmax = xmin;
        }
        const int cnt = xmax - xmin + 1;
        tmp_w.resize(static_cast<size_t>(cnt));
        double wsum = 0.0;
        for (int k = 0; k < cnt; ++k) {
            double dist = ((static_cast<double>(xmin + k) + 0.5) - center) * inv_scale;
            double w = cubic_keys_m05(dist);
            tmp_w[static_cast<size_t>(k)] = w;
            wsum += w;
        }
        plan.start[static_cast<size_t>(dst_i)] = xmin;
        plan.count[static_cast<size_t>(dst_i)] = cnt;
        plan.weight_off[static_cast<size_t>(dst_i)] = static_cast<int>(plan.weights.size());
        if (std::fabs(wsum) > 1e-12) {
            double inv = 1.0 / wsum;
            for (int k = 0; k < cnt; ++k) plan.weights.push_back(static_cast<float>(tmp_w[static_cast<size_t>(k)] * inv));
        } else {
            float eq = 1.0f / static_cast<float>(cnt);
            for (int k = 0; k < cnt; ++k) plan.weights.push_back(eq);
        }
    }
    return plan;
}

} // namespace

// ============================================================================
// VisionEmbeddingCache Implementation (64-Slot Thread-Safe LRU)
// ============================================================================

VisionEmbeddingCache::VisionEmbeddingCache(size_t capacity)
    : capacity_(std::max<size_t>(1, capacity)) {}

std::shared_ptr<const VisionCacheValue> VisionEmbeddingCache::get(const VisionCacheKey& key) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(key);
    if (it == map_.end()) {
        ++misses_;
        return nullptr;
    }
    ++hits_;
    if (it->second != lru_.begin()) {
        lru_.splice(lru_.begin(), lru_, it->second);
    }
    return it->second->value;
}

void VisionEmbeddingCache::put(const VisionCacheKey& key, VisionImageGrid grid,
                               std::vector<uint16_t> embeds_bf16) {
    auto val = std::make_shared<VisionCacheValue>(VisionCacheValue{grid, std::move(embeds_bf16)});
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(key);
    if (it != map_.end()) {
        it->second->value = std::move(val);
        if (it->second != lru_.begin()) {
            lru_.splice(lru_.begin(), lru_, it->second);
        }
        return;
    }
    while (lru_.size() >= capacity_) {
        map_.erase(lru_.back().key);
        lru_.pop_back();
    }
    lru_.push_front(Entry{key, std::move(val)});
    map_[key] = lru_.begin();
}

void VisionEmbeddingCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    lru_.clear();
    map_.clear();
    hits_ = 0;
    misses_ = 0;
}

size_t VisionEmbeddingCache::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return lru_.size();
}

uint64_t VisionEmbeddingCache::hits() const {
    std::lock_guard<std::mutex> lk(mu_);
    return hits_;
}

uint64_t VisionEmbeddingCache::misses() const {
    std::lock_guard<std::mutex> lk(mu_);
    return misses_;
}

// ============================================================================
// Security-Hardened URI Decode + Memory-Safe Google Wuffs v0.4 Image Decode
// ============================================================================

bool decode_image_data_uri(
    const std::string& url,
    std::vector<uint8_t>& out_bytes,
    std::string* err,
    bool allow_local_files)
{
    out_bytes.clear();
    size_t b = 0, e = url.size();
    while (b < e && std::isspace(static_cast<unsigned char>(url[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(url[e - 1]))) --e;
    if (b >= e) {
        if (err) *err = "Empty image URL";
        return false;
    }
    std::string_view sv(url.data() + b, e - b);

    if (starts_with_icase(sv, "http://") || starts_with_icase(sv, "https://")) {
        if (err) *err = "External http(s) image URLs are disabled; pass data:image/...;base64,...";
        return false;
    }

    if (starts_with_icase(sv, "data:")) {
        if (!starts_with_icase(sv, "data:image/")) {
            if (err) *err = "Only data:image/<fmt>;base64,... URIs are accepted";
            return false;
        }
        const size_t comma = sv.find(',');
        if (comma == std::string_view::npos) {
            if (err) *err = "Malformed data:image URI (missing comma)";
            return false;
        }
        if (!contains_icase(sv.substr(0, comma), ";base64")) {
            if (err) *err = "data:image URI must specify ;base64 encoding";
            return false;
        }
        return b64_decode_rfc4648(sv.substr(comma + 1), out_bytes, err);
    }

    if (starts_with_icase(sv, "file://")) {
        if (!allow_local_files) {
            if (err) *err = "Local file:// image URLs are disabled (security policy)";
            return false;
        }
        std::string local_path(sv.substr(7));
        std::ifstream ifs(local_path, std::ios::binary | std::ios::ate);
        if (!ifs) { if (err) *err = "Cannot open local image file: " + local_path; return false; }
        std::streamsize sz = ifs.tellg();
        if (sz <= 0 || static_cast<size_t>(sz) > kVisionMaxRawImageBytes) {
            if (err) *err = "Invalid local image file size";
            return false;
        }
        out_bytes.resize(static_cast<size_t>(sz));
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(out_bytes.data()), sz)) {
            out_bytes.clear();
            if (err) *err = "Failed reading local image file";
            return false;
        }
        return true;
    }

    if (!sv.empty() && sv[0] == '/') {
        if (!allow_local_files) {
            if (err) *err = "Local filesystem image paths are disabled (security policy)";
            return false;
        }
        std::string local_path(sv);
        std::ifstream ifs(local_path, std::ios::binary | std::ios::ate);
        if (!ifs) { if (err) *err = "Cannot open local image file: " + local_path; return false; }
        std::streamsize sz = ifs.tellg();
        if (sz <= 0 || static_cast<size_t>(sz) > kVisionMaxRawImageBytes) {
            if (err) *err = "Invalid local image file size";
            return false;
        }
        out_bytes.resize(static_cast<size_t>(sz));
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(out_bytes.data()), sz)) {
            out_bytes.clear();
            if (err) *err = "Failed reading local image file";
            return false;
        }
        return true;
    }

    if (err) *err = "Image URL must use strict data:image/<fmt>;base64,... format";
    return false;
}

bool decode_raw_image_to_rgb(
    const std::vector<uint8_t>& raw_bytes,
    std::vector<uint8_t>& out_rgb,
    int& out_w,
    int& out_h,
    std::string* err)
{
    out_rgb.clear();
    out_w = 0;
    out_h = 0;
    if (raw_bytes.empty() || raw_bytes.size() > kVisionMaxRawImageBytes ||
        raw_bytes.size() > static_cast<size_t>(INT_MAX)) {
        if (err) *err = "Image payload empty or exceeds 128 MiB limit";
        return false;
    }

    // Memory-safe Google Wuffs v0.4 decode (PNG, JPEG, GIF, BMP, WebP):
    //   - Compile-time bounds-verified decoder (zero OOB/UB!)
    //   - Enforces max_incl_dimension <= 16384, pixels <= 64M, workbuf <= 128 MiB BEFORE alloc!
    wuffs_aux::sync_io::MemoryInput input(raw_bytes.data(), raw_bytes.size());
    SybilaWuffsImageCallbacks callbacks;
    wuffs_aux::DecodeImageResult res = wuffs_aux::DecodeImage(
        callbacks,
        input,
        wuffs_aux::DecodeImageArgQuirks::DefaultValue(),
        wuffs_aux::DecodeImageArgFlags::DefaultValue(),
        wuffs_aux::DecodeImageArgPixelBlend(WUFFS_BASE__PIXEL_BLEND__SRC),
        wuffs_aux::DecodeImageArgBackgroundColor(0x00000000u),
        wuffs_aux::DecodeImageArgMaxInclDimension(static_cast<uint32_t>(kVisionMaxImageDim)));

    if (!res.error_message.empty() || !res.pixbuf.pixcfg.is_valid()) {
        if (err) {
            *err = "Wuffs image decode failed: " +
                   (res.error_message.empty() ? std::string("invalid pixel buffer") : res.error_message);
        }
        return false;
    }

    const uint32_t w_u32 = res.pixbuf.pixcfg.width();
    const uint32_t h_u32 = res.pixbuf.pixcfg.height();
    if (w_u32 == 0 || h_u32 == 0 ||
        w_u32 > static_cast<uint32_t>(kVisionMaxImageDim) ||
        h_u32 > static_cast<uint32_t>(kVisionMaxImageDim) ||
        static_cast<uint64_t>(w_u32) * static_cast<uint64_t>(h_u32) >
            static_cast<uint64_t>(kVisionMaxImagePixelsCap)) {
        if (err) *err = "Wuffs decoded dimensions exceed 16384 / 64M pixel safety limit";
        return false;
    }

    const wuffs_base__table_u8 tab = res.pixbuf.plane(0);
    if (!tab.ptr || tab.width < static_cast<size_t>(w_u32) * 4u || tab.height < static_cast<size_t>(h_u32)) {
        if (err) *err = "Wuffs decoded plane layout invalid";
        return false;
    }

    const int w = static_cast<int>(w_u32);
    const int h = static_cast<int>(h_u32);

    // Composite RGBA_NONPREMUL over white background (exact PIL/mistral_common/HF behavior!)
    out_rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    uint8_t* dst = out_rgb.data();
    for (int y = 0; y < h; ++y) {
        const uint8_t* src = tab.ptr + static_cast<size_t>(y) * tab.stride;
        for (int x = 0; x < w; ++x) {
            const uint32_t r = src[static_cast<size_t>(x) * 4u + 0u];
            const uint32_t g = src[static_cast<size_t>(x) * 4u + 1u];
            const uint32_t b = src[static_cast<size_t>(x) * 4u + 2u];
            const uint32_t a = src[static_cast<size_t>(x) * 4u + 3u];
            if (a == 255u) {
                dst[0] = static_cast<uint8_t>(r);
                dst[1] = static_cast<uint8_t>(g);
                dst[2] = static_cast<uint8_t>(b);
            } else {
                const uint32_t inv_a = 255u - a;
                dst[0] = static_cast<uint8_t>((r * a + 255u * inv_a + 127u) / 255u);
                dst[1] = static_cast<uint8_t>((g * a + 255u * inv_a + 127u) / 255u);
                dst[2] = static_cast<uint8_t>((b * a + 255u * inv_a + 127u) / 255u);
            }
            dst += 3;
        }
    }
    out_w = w;
    out_h = h;
    return true;
}

// ============================================================================
// Separable Bicubic Resizers (OpenCV Keys -0.75 & PIL/PyTorch Keys -0.5)
// ============================================================================

void resize_rgb_bicubic_opencv(
    const uint8_t* src_rgb, int src_w, int src_h,
    std::vector<float>& dst_rgb, int dst_w, int dst_h)
{
    dst_rgb.clear();
    if (!src_rgb || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return;
    if (src_w > kVisionMaxImageDim || src_h > kVisionMaxImageDim ||
        dst_w > kVisionMaxImageDim || dst_h > kVisionMaxImageDim ||
        static_cast<int64_t>(dst_h) * static_cast<int64_t>(dst_w) > kVisionMaxImagePixelsCap ||
        static_cast<int64_t>(src_h) * static_cast<int64_t>(dst_w) > kVisionMaxImagePixelsCap) {
        return;
    }
    dst_rgb.resize(static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w) * 3);
    if (src_w == dst_w && src_h == dst_h) {
        for (size_t i = 0; i < dst_rgb.size(); ++i) dst_rgb[i] = static_cast<float>(src_rgb[i]);
        return;
    }
    const double sx = static_cast<double>(src_w) / static_cast<double>(dst_w);
    const double sy = static_cast<double>(src_h) / static_cast<double>(dst_h);
    struct Tap4 { int idx[4]; float w[4]; };
    auto build_taps = [](int src_n, int dst_n, double scale) {
        std::vector<Tap4> taps(static_cast<size_t>(dst_n));
        for (int d = 0; d < dst_n; ++d) {
            const double f = (static_cast<double>(d) + 0.5) * scale - 0.5;
            const int i0 = static_cast<int>(std::floor(f));
            const double frac = f - static_cast<double>(i0);
            for (int k = 0; k < 4; ++k) {
                taps[static_cast<size_t>(d)].idx[k] = std::clamp(i0 + (k - 1), 0, src_n - 1);
                taps[static_cast<size_t>(d)].w[k] = static_cast<float>(cubic_keys_m075(frac - static_cast<double>(k - 1)));
            }
        }
        return taps;
    };
    const auto xtaps = build_taps(src_w, dst_w, sx);
    const auto ytaps = build_taps(src_h, dst_h, sy);

    std::vector<float> tmp(static_cast<size_t>(src_h) * static_cast<size_t>(dst_w) * 3);
    for (int y = 0; y < src_h; ++y) {
        const uint8_t* srow = src_rgb + static_cast<size_t>(y) * static_cast<size_t>(src_w) * 3;
        float* trow = tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(dst_w) * 3;
        for (int dx = 0; dx < dst_w; ++dx) {
            const Tap4& t = xtaps[static_cast<size_t>(dx)];
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const uint8_t* px = srow + static_cast<size_t>(t.idx[k]) * 3;
                const float wk = t.w[k];
                r += wk * static_cast<float>(px[0]);
                g += wk * static_cast<float>(px[1]);
                b += wk * static_cast<float>(px[2]);
            }
            float* op = trow + static_cast<size_t>(dx) * 3;
            op[0] = r; op[1] = g; op[2] = b;
        }
    }
    const size_t row_f = static_cast<size_t>(dst_w) * 3;
    for (int dy = 0; dy < dst_h; ++dy) {
        const Tap4& t = ytaps[static_cast<size_t>(dy)];
        float* drow = dst_rgb.data() + static_cast<size_t>(dy) * row_f;
        const float* r0 = tmp.data() + static_cast<size_t>(t.idx[0]) * row_f;
        const float* r1 = tmp.data() + static_cast<size_t>(t.idx[1]) * row_f;
        const float* r2 = tmp.data() + static_cast<size_t>(t.idx[2]) * row_f;
        const float* r3 = tmp.data() + static_cast<size_t>(t.idx[3]) * row_f;
        const float w0 = t.w[0], w1 = t.w[1], w2 = t.w[2], w3 = t.w[3];
        for (size_t i = 0; i < row_f; ++i) {
            drow[i] = w0 * r0[i] + w1 * r1[i] + w2 * r2[i] + w3 * r3[i];
        }
    }
}

void resize_rgb_bicubic_pil(
    const uint8_t* src_rgb, int src_w, int src_h,
    std::vector<float>& dst_rgb, int dst_w, int dst_h)
{
    dst_rgb.clear();
    if (!src_rgb || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return;
    if (src_w > kVisionMaxImageDim || src_h > kVisionMaxImageDim ||
        dst_w > kVisionMaxImageDim || dst_h > kVisionMaxImageDim ||
        static_cast<int64_t>(dst_h) * static_cast<int64_t>(dst_w) > kVisionMaxImagePixelsCap ||
        static_cast<int64_t>(src_h) * static_cast<int64_t>(dst_w) > kVisionMaxImagePixelsCap) {
        return;
    }
    dst_rgb.resize(static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w) * 3);
    if (src_w == dst_w && src_h == dst_h) {
        for (size_t i = 0; i < dst_rgb.size(); ++i) dst_rgb[i] = static_cast<float>(src_rgb[i]);
        return;
    }
    const auto x_plan = build_pil_bicubic_plan(src_w, dst_w);
    const auto y_plan = build_pil_bicubic_plan(src_h, dst_h);

    std::vector<float> tmp(static_cast<size_t>(src_h) * static_cast<size_t>(dst_w) * 3);
    for (int y = 0; y < src_h; ++y) {
        const uint8_t* srow = src_rgb + static_cast<size_t>(y) * static_cast<size_t>(src_w) * 3;
        float* trow = tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(dst_w) * 3;
        for (int dx = 0; dx < dst_w; ++dx) {
            const int x0 = x_plan.start[static_cast<size_t>(dx)];
            const int cnt = x_plan.count[static_cast<size_t>(dx)];
            const float* w = x_plan.weights.data() + x_plan.weight_off[static_cast<size_t>(dx)];
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = 0; k < cnt; ++k) {
                const float wk = w[k];
                const uint8_t* px = srow + static_cast<size_t>(x0 + k) * 3;
                r += wk * static_cast<float>(px[0]);
                g += wk * static_cast<float>(px[1]);
                b += wk * static_cast<float>(px[2]);
            }
            float* op = trow + static_cast<size_t>(dx) * 3;
            op[0] = r; op[1] = g; op[2] = b;
        }
    }
    const size_t row_f = static_cast<size_t>(dst_w) * 3;
    for (int dy = 0; dy < dst_h; ++dy) {
        const int y0 = y_plan.start[static_cast<size_t>(dy)];
        const int cnt = y_plan.count[static_cast<size_t>(dy)];
        const float* w = y_plan.weights.data() + y_plan.weight_off[static_cast<size_t>(dy)];
        float* drow = dst_rgb.data() + static_cast<size_t>(dy) * row_f;
        const float w0 = w[0];
        const float* s0 = tmp.data() + static_cast<size_t>(y0) * row_f;
        for (size_t i = 0; i < row_f; ++i) drow[i] = w0 * s0[i];
        for (int k = 1; k < cnt; ++k) {
            const float wk = w[k];
            const float* sk = tmp.data() + static_cast<size_t>(y0 + k) * row_f;
            for (size_t i = 0; i < row_f; ++i) drow[i] += wk * sk[i];
        }
        for (size_t i = 0; i < row_f; ++i) drow[i] = std::min(255.0f, std::max(0.0f, drow[i]));
    }
}

// ============================================================================
// Pixtral (NemoChonk) Grid, Token Expansion, 2D RoPE & Patch Packing
// ============================================================================

VisionImageGrid compute_pixtral_image_grid(
    int orig_w, int orig_h, int max_image_size, int patch_size, int spatial_merge_size)
{
    VisionImageGrid g;
    if (orig_w <= 0 || orig_h <= 0 || patch_size <= 0 || spatial_merge_size <= 0) return g;
    if (patch_size > kVisionMaxImageDim || spatial_merge_size > 256) return g;
    const int64_t step64 = static_cast<int64_t>(patch_size) * static_cast<int64_t>(spatial_merge_size);
    if (step64 <= 0 || step64 > kVisionMaxImageDim) return g;
    const int64_t capped_max = std::clamp<int64_t>(max_image_size, step64, kVisionMaxImageDim);
    const double max_sz = static_cast<double>(capped_max);
    const double ratio = std::max(static_cast<double>(orig_h) / max_sz, static_cast<double>(orig_w) / max_sz);
    int64_t rw = orig_w, rh = orig_h;
    if (ratio > 1.0) {
        rw = std::max<int64_t>(1, static_cast<int64_t>(std::nearbyint(static_cast<double>(orig_w) / ratio)));
        rh = std::max<int64_t>(1, static_cast<int64_t>(std::nearbyint(static_cast<double>(orig_h) / ratio)));
    }
    const int64_t mw = (rw - 1) / step64 + 1;
    const int64_t mh = (rh - 1) / step64 + 1;
    const int64_t gw = mw * static_cast<int64_t>(spatial_merge_size);
    const int64_t gh = mh * static_cast<int64_t>(spatial_merge_size);
    if (mw <= 0 || mh <= 0 || gw > kVisionMaxImageDim || gh > kVisionMaxImageDim) return g;
    g.grid_t   = 1;
    g.merged_w = static_cast<int>(mw);
    g.merged_h = static_cast<int>(mh);
    g.grid_w   = static_cast<int>(gw);
    g.grid_h   = static_cast<int>(gh);
    return g;
}

bool expand_pixtral_image_tokens(
    const std::vector<int32_t>& unexpanded_ids,
    const std::vector<VisionImageGrid>& grids,
    const std::vector<Digest256>& digests,
    std::vector<int32_t>& out_expanded_ids,
    std::vector<int32_t>& out_vis_map,
    std::vector<ImageHashSpan>& out_spans,
    int32_t img_token_id,
    int32_t img_break_id,
    int32_t img_end_id)
{
    size_t extra = 0;
    for (const auto& g : grids) extra += static_cast<size_t>(std::max(0, g.pixtral_seq_tokens()));
    out_expanded_ids.clear();
    out_vis_map.clear();
    out_spans.clear();
    out_expanded_ids.reserve(unexpanded_ids.size() + extra);
    out_vis_map.reserve(unexpanded_ids.size() + extra);
    out_spans.reserve(grids.size());

    size_t img_idx = 0;
    int32_t vis_offset = 0;
    for (int32_t tid : unexpanded_ids) {
        if (tid == img_token_id) {
            if (img_idx >= grids.size()) return false;
            const auto& g = grids[img_idx];
            if (g.merged_h <= 0 || g.merged_w <= 0) return false;
            const int32_t span_start = static_cast<int32_t>(out_expanded_ids.size());
            for (int r = 0; r < g.merged_h; ++r) {
                for (int c = 0; c < g.merged_w; ++c) {
                    out_expanded_ids.push_back(img_token_id);
                    out_vis_map.push_back(vis_offset++);
                }
                out_expanded_ids.push_back((r + 1 == g.merged_h) ? img_end_id : img_break_id);
                out_vis_map.push_back(-1);
            }
            const int32_t span_len = static_cast<int32_t>(out_expanded_ids.size()) - span_start;
            Digest256 dig = (img_idx < digests.size()) ? digests[img_idx] : kZeroDigest256;
            out_spans.push_back(ImageHashSpan{span_start, span_len, dig});
            ++img_idx;
        } else {
            out_expanded_ids.push_back(tid);
            out_vis_map.push_back(-1);
        }
    }
    return img_idx == grids.size();
}

void precompute_pixtral_rope_2d(
    int grid_h, int grid_w,
    std::vector<float>& out_cos,
    std::vector<float>& out_sin,
    int head_dim,
    double theta)
{
    out_cos.clear();
    out_sin.clear();
    if (grid_h <= 0 || grid_w <= 0 || head_dim < 4 || theta <= 0.0 || !std::isfinite(theta)) return;
    if (static_cast<int64_t>(grid_h) * static_cast<int64_t>(grid_w) > kVisionMaxImagePixelsCap) return;
    const int half_dim = head_dim / 2;
    const int quarter_dim = half_dim / 2;
    const size_t n_patches = static_cast<size_t>(grid_h) * static_cast<size_t>(grid_w);
    out_cos.resize(n_patches * static_cast<size_t>(half_dim));
    out_sin.resize(n_patches * static_cast<size_t>(half_dim));

    std::vector<double> inv_freq(static_cast<size_t>(half_dim));
    for (int k = 0; k < half_dim; ++k) {
        inv_freq[static_cast<size_t>(k)] = 1.0 / std::pow(theta, (2.0 * k) / static_cast<double>(head_dim));
    }
    for (int r = 0; r < grid_h; ++r) {
        for (int c = 0; c < grid_w; ++c) {
            const size_t base = (static_cast<size_t>(r) * static_cast<size_t>(grid_w) +
                                 static_cast<size_t>(c)) * static_cast<size_t>(half_dim);
            for (int j = 0; j < quarter_dim; ++j) {
                const double ah = static_cast<double>(r) * inv_freq[static_cast<size_t>(2 * j)];
                out_cos[base + static_cast<size_t>(j)] = static_cast<float>(std::cos(ah));
                out_sin[base + static_cast<size_t>(j)] = static_cast<float>(std::sin(ah));
                const double aw = static_cast<double>(c) * inv_freq[static_cast<size_t>(2 * j + 1)];
                out_cos[base + static_cast<size_t>(quarter_dim + j)] = static_cast<float>(std::cos(aw));
                out_sin[base + static_cast<size_t>(quarter_dim + j)] = static_cast<float>(std::sin(aw));
            }
        }
    }
}

void resize_normalize_pack_pixtral_patches(
    const uint8_t* src_rgb, int src_w, int src_h,
    const VisionImageGrid& grid,
    std::vector<uint16_t>& out_patches_bf16,
    int patch_size)
{
    out_patches_bf16.clear();
    if (!src_rgb || src_w <= 0 || src_h <= 0 || grid.grid_w <= 0 || grid.grid_h <= 0 || patch_size <= 0) return;
    const int64_t dst_w64 = static_cast<int64_t>(grid.grid_w) * static_cast<int64_t>(patch_size);
    const int64_t dst_h64 = static_cast<int64_t>(grid.grid_h) * static_cast<int64_t>(patch_size);
    if (dst_w64 > kVisionMaxImageDim || dst_h64 > kVisionMaxImageDim ||
        dst_w64 * dst_h64 > kVisionMaxImagePixelsCap) return;
    const int dst_w = static_cast<int>(dst_w64);
    const int dst_h = static_cast<int>(dst_h64);
    const size_t n_patches = static_cast<size_t>(grid.grid_h) * static_cast<size_t>(grid.grid_w);
    const size_t patch_dim = 3u * static_cast<size_t>(patch_size) * static_cast<size_t>(patch_size);
    out_patches_bf16.resize(n_patches * patch_dim);

    std::vector<float> dst_rgb;
    resize_rgb_bicubic_opencv(src_rgb, src_w, src_h, dst_rgb, dst_w, dst_h);
    if (dst_rgb.size() < static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w) * 3u) {
        out_patches_bf16.clear();
        return;
    }

    constexpr float kInv255 = 1.0f / 255.0f;
    const size_t pp = static_cast<size_t>(patch_size) * static_cast<size_t>(patch_size);
    for (int pr = 0; pr < grid.grid_h; ++pr) {
        for (int pc = 0; pc < grid.grid_w; ++pc) {
            uint16_t* dst = out_patches_bf16.data() +
                            (static_cast<size_t>(pr) * static_cast<size_t>(grid.grid_w) +
                             static_cast<size_t>(pc)) * patch_dim;
            for (int dy = 0; dy < patch_size; ++dy) {
                const float* row_ptr = dst_rgb.data() + static_cast<size_t>(pr * patch_size + dy) * static_cast<size_t>(dst_w) * 3;
                for (int dx = 0; dx < patch_size; ++dx) {
                    const float* px = row_ptr + static_cast<size_t>(pc * patch_size + dx) * 3;
                    const size_t pix_off = static_cast<size_t>(dy) * static_cast<size_t>(patch_size) + static_cast<size_t>(dx);
                    for (int c = 0; c < 3; ++c) {
                        const float v = (px[c] * kInv255 - kPixtralMean[c]) / kPixtralStd[c];
                        dst[static_cast<size_t>(c) * pp + pix_off] = f32_to_bf16_rne_cpu(v);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Qwen4 Smart Resize & 3D M-RoPE Token Expansion
// ============================================================================

bool compute_qwen4_smart_resize(
    int orig_h, int orig_w, int min_pixels, int max_pixels,
    VisionImageGrid& out_grid, std::string* err)
{
    constexpr int64_t kFactor = kQwen4VisPatchSize * kQwen4VisSpatialMergeSize; // 32
    if (orig_h <= 0 || orig_w <= 0 || orig_h > kVisionMaxImageDim || orig_w > kVisionMaxImageDim) {
        if (err) *err = "Invalid Qwen4 image dimensions";
        return false;
    }
    const int64_t max_d = std::max<int64_t>(orig_h, orig_w);
    const int64_t min_d = std::min<int64_t>(orig_h, orig_w);
    if (max_d > 200LL * min_d) {
        if (err) *err = "Image aspect ratio exceeds 200:1 limit";
        return false;
    }
    const int64_t eff_max = std::clamp<int64_t>(max_pixels, kFactor * kFactor, kVisionMaxImagePixelsCap);
    const int64_t eff_min = std::min<int64_t>(std::max<int64_t>(min_pixels, kFactor * kFactor), eff_max);

    int64_t h_bar = std::max<int64_t>(kFactor, static_cast<int64_t>(std::nearbyint(static_cast<double>(orig_h) / kFactor)) * kFactor);
    int64_t w_bar = std::max<int64_t>(kFactor, static_cast<int64_t>(std::nearbyint(static_cast<double>(orig_w) / kFactor)) * kFactor);
    const int64_t area = h_bar * w_bar;
    if (area > eff_max) {
        const double beta = std::sqrt((static_cast<double>(orig_h) * static_cast<double>(orig_w)) / static_cast<double>(eff_max));
        h_bar = std::max<int64_t>(kFactor, static_cast<int64_t>(std::floor(static_cast<double>(orig_h) / beta / kFactor)) * kFactor);
        w_bar = std::max<int64_t>(kFactor, static_cast<int64_t>(std::floor(static_cast<double>(orig_w) / beta / kFactor)) * kFactor);
    } else if (area < eff_min) {
        const double beta = std::sqrt(static_cast<double>(eff_min) / (static_cast<double>(orig_h) * static_cast<double>(orig_w)));
        h_bar = std::max<int64_t>(kFactor, static_cast<int64_t>(std::ceil(static_cast<double>(orig_h) * beta / kFactor)) * kFactor);
        w_bar = std::max<int64_t>(kFactor, static_cast<int64_t>(std::ceil(static_cast<double>(orig_w) * beta / kFactor)) * kFactor);
    }
    if (h_bar > kVisionMaxImageDim || w_bar > kVisionMaxImageDim ||
        h_bar * w_bar > kVisionMaxImagePixelsCap) {
        if (err) *err = "Resized Qwen4 image exceeds safety pixel limit";
        return false;
    }
    out_grid.grid_t   = 1;
    out_grid.grid_h   = static_cast<int>(h_bar / kQwen4VisPatchSize);
    out_grid.grid_w   = static_cast<int>(w_bar / kQwen4VisPatchSize);
    out_grid.merged_h = out_grid.grid_h / kQwen4VisSpatialMergeSize;
    out_grid.merged_w = out_grid.grid_w / kQwen4VisSpatialMergeSize;
    return true;
}

bool expand_qwen4_vision_tokens_and_mrope(
    const std::vector<int32_t>& unexpanded_ids,
    const std::vector<VisionImageGrid>& grids,
    const std::vector<Digest256>& digests,
    std::vector<int32_t>& out_expanded_ids,
    std::vector<int32_t>& out_vis_map,
    std::vector<int64_t>& out_mrope_pos_3d,
    int64_t& out_mrope_delta,
    std::vector<ImageHashSpan>& out_spans,
    int32_t img_token_id)
{
    out_expanded_ids.clear();
    out_vis_map.clear();
    out_mrope_pos_3d.clear();
    out_spans.clear();
    out_mrope_delta = 0;

    size_t est = unexpanded_ids.size();
    for (const auto& g : grids) est += static_cast<size_t>(std::max(0, g.merged_tokens()));
    out_expanded_ids.reserve(est);
    out_vis_map.reserve(est);
    out_mrope_pos_3d.reserve(est * 3);
    out_spans.reserve(grids.size());

    size_t img_idx = 0;
    int32_t vis_cursor = 0;
    int64_t cur_pos = 0;
    int64_t max_pos = -1;

    for (int32_t tok : unexpanded_ids) {
        if (tok == img_token_id) {
            if (img_idx >= grids.size()) return false;
            const auto& g = grids[img_idx];
            const int llm_t = std::max(g.grid_t, 1);
            const int llm_h = g.merged_h;
            const int llm_w = g.merged_w;
            if (llm_h <= 0 || llm_w <= 0) return false;
            const int32_t span_start = static_cast<int32_t>(out_expanded_ids.size());
            for (int tt = 0; tt < llm_t; ++tt) {
                const int64_t pt = cur_pos + tt;
                for (int hh = 0; hh < llm_h; ++hh) {
                    const int64_t ph = cur_pos + hh;
                    for (int ww = 0; ww < llm_w; ++ww) {
                        const int64_t pw = cur_pos + ww;
                        out_expanded_ids.push_back(img_token_id);
                        out_vis_map.push_back(vis_cursor++);
                        out_mrope_pos_3d.push_back(pt);
                        out_mrope_pos_3d.push_back(ph);
                        out_mrope_pos_3d.push_back(pw);
                        max_pos = std::max(max_pos, std::max({pt, ph, pw}));
                    }
                }
            }
            const int32_t span_len = static_cast<int32_t>(out_expanded_ids.size()) - span_start;
            Digest256 dig = (img_idx < digests.size()) ? digests[img_idx] : kZeroDigest256;
            out_spans.push_back(ImageHashSpan{span_start, span_len, dig});
            cur_pos += static_cast<int64_t>(std::max({llm_t, llm_h, llm_w}));
            ++img_idx;
        } else {
            out_expanded_ids.push_back(tok);
            out_vis_map.push_back(-1);
            out_mrope_pos_3d.push_back(cur_pos);
            out_mrope_pos_3d.push_back(cur_pos);
            out_mrope_pos_3d.push_back(cur_pos);
            if (cur_pos > max_pos) max_pos = cur_pos;
            cur_pos += 1;
        }
    }
    if (!out_expanded_ids.empty()) {
        out_mrope_delta = (max_pos + 1) - static_cast<int64_t>(out_expanded_ids.size());
    }
    return img_idx == grids.size();
}

// ============================================================================
// DeepSeek-V4.1 Resized Grid & Image Span Expansion
// ============================================================================

bool compute_dsv41_resized_grid(
    int orig_w, int orig_h, int max_image_tokens, int min_pixels,
    VisionImageGrid& out_grid, std::string* err,
    int patch_size, int downsample_ratio)
{
    if (orig_w <= 0 || orig_h <= 0 || orig_w > kVisionMaxImageDim || orig_h > kVisionMaxImageDim ||
        patch_size <= 0 || patch_size > 256 || downsample_ratio <= 0 || downsample_ratio > 64) {
        if (err) *err = "Invalid DSV4.1 image dimensions";
        return false;
    }
    const int64_t p         = static_cast<int64_t>(patch_size);
    const int64_t ds        = static_cast<int64_t>(downsample_ratio);
    const int64_t cell      = p * ds;
    const int64_t max_n_tok = std::clamp<int64_t>(max_image_tokens, 4, 65536);
    const double  min_px    = static_cast<double>(std::clamp<int64_t>(min_pixels, 0, kVisionMaxImagePixelsCap));

    // Official plan_image_grid: upscale tiny images to min_pixels, then ceil to patch_size (mod 14).
    int64_t w = orig_w;
    int64_t h = orig_h;
    if (min_px > 0.0 && static_cast<double>(w) * static_cast<double>(h) < min_px) {
        const double ratio = std::sqrt(min_px / (static_cast<double>(w) * static_cast<double>(h)));
        w = std::max<int64_t>(1, static_cast<int64_t>(static_cast<double>(w) * ratio));
        h = std::max<int64_t>(1, static_cast<int64_t>(static_cast<double>(h) * ratio));
    }

    auto ceil_div = [](int64_t a, int64_t b) -> int64_t {
        return (a + b - 1) / b;
    };
    int64_t best_w = ceil_div(w, p) * p;
    int64_t best_h = ceil_div(h, p) * p;

    auto calc_llm_grid = [&](int64_t bh, int64_t bw, int64_t& lh, int64_t& lw) {
        lh = std::max<int64_t>(1, ceil_div(bh / p, ds));
        lw = std::max<int64_t>(1, ceil_div(bw / p, ds));
    };
    auto calc_num_toks = [](int64_t lh, int64_t lw) -> int64_t {
        return lh * (lw + 1) + 2;
    };

    int64_t n_llm_h = 0, n_llm_w = 0;
    calc_llm_grid(best_h, best_w, n_llm_h, n_llm_w);

    // Official safe_resize + solve_resize_ratio: enforce n_llm_h * (n_llm_w + 1) + 2 <= max_n_tok.
    if (calc_num_toks(n_llm_h, n_llm_w) > max_n_tok) {
        const double r       = static_cast<double>(h) / static_cast<double>(w);
        const double max_w_f = std::sqrt(static_cast<double>(max_n_tok - 2) / r + 0.25) - 0.5;
        const double max_h_f = max_w_f * r;
        if (max_w_f < 1.0) {
            best_h = std::max<int64_t>(1, (max_n_tok - 2) / 2) * cell;
            best_w = cell;
        } else if (max_h_f < 1.0) {
            best_h = cell;
            best_w = std::max<int64_t>(1, max_n_tok - 3) * cell;
        } else {
            const double beta = std::min(
                std::floor(max_w_f) * static_cast<double>(cell) / static_cast<double>(w),
                std::floor(max_h_f) * static_cast<double>(cell) / static_cast<double>(h));
            best_h = std::max<int64_t>(1, static_cast<int64_t>(std::floor(static_cast<double>(h) * beta / static_cast<double>(p)))) * p;
            best_w = std::max<int64_t>(1, static_cast<int64_t>(std::floor(static_cast<double>(w) * beta / static_cast<double>(p)))) * p;
        }
        calc_llm_grid(best_h, best_w, n_llm_h, n_llm_w);
    }

    const int64_t n_vit_h = best_h / p;
    const int64_t n_vit_w = best_w / p;
    if (n_vit_h <= 0 || n_vit_w <= 0 || n_vit_h > kVisionMaxImageDim || n_vit_w > kVisionMaxImageDim) {
        if (err) *err = "Resized DSV4.1 grid exceeds dimension limit";
        return false;
    }
    out_grid.grid_t   = 1;
    out_grid.grid_h   = static_cast<int>(n_vit_h);
    out_grid.grid_w   = static_cast<int>(n_vit_w);
    out_grid.merged_h = static_cast<int>(n_llm_h);
    out_grid.merged_w = static_cast<int>(n_llm_w);
    return true;
}

std::vector<int8_t> build_dsv41_image_token_types(int merged_h, int merged_w) {
    if (merged_h <= 0 || merged_w <= 0) return {};
    const size_t h = static_cast<size_t>(merged_h);
    const size_t w = static_cast<size_t>(merged_w);
    const size_t total = 2u + h * (w + 1u);
    std::vector<int8_t> types(total, kDsv41TokTypeImage);
    types[0] = kDsv41TokTypeImageStart;
    for (size_t r = 0; r < h; ++r) {
        types[1u + r * (w + 1u) + w] = kDsv41TokTypeImageNewline;
    }
    types[total - 1u] = kDsv41TokTypeImageEnd;
    return types;
}

bool expand_dsv41_image_tokens(
    const std::vector<int32_t>& unexpanded_ids,
    const std::vector<VisionImageGrid>& grids,
    const std::vector<Digest256>& digests,
    std::vector<int32_t>& out_expanded_ids,
    std::vector<int32_t>& out_vis_map,
    std::vector<ImageHashSpan>& out_spans,
    int32_t img_token_id)
{
    size_t extra = 0;
    for (const auto& g : grids) extra += static_cast<size_t>(std::max(0, g.dsv41_seq_tokens()));
    out_expanded_ids.clear();
    out_vis_map.clear();
    out_spans.clear();
    out_expanded_ids.reserve(unexpanded_ids.size() + extra);
    out_vis_map.reserve(unexpanded_ids.size() + extra);
    out_spans.reserve(grids.size());

    size_t img_idx = 0;
    int32_t vis_cursor = 0;
    for (int32_t tid : unexpanded_ids) {
        if (tid == img_token_id) {
            if (img_idx >= grids.size()) return false;
            const auto& g = grids[img_idx];
            const int span_len = g.dsv41_seq_tokens();
            if (g.merged_h <= 0 || g.merged_w <= 0 || span_len <= 0) return false;
            const int32_t span_start = static_cast<int32_t>(out_expanded_ids.size());
            // Every row in [IMAGE_START, (IMAGE*w, IMAGE_NEWLINE)*h, IMAGE_END] maps 1-to-1
            // to its pre-spliced embedding row in Dsv41ViT's output!
            for (int k = 0; k < span_len; ++k) {
                out_expanded_ids.push_back(img_token_id);
                out_vis_map.push_back(vis_cursor++);
            }
            Digest256 dig = (img_idx < digests.size()) ? digests[img_idx] : kZeroDigest256;
            out_spans.push_back(ImageHashSpan{span_start, span_len, dig});
            ++img_idx;
        } else {
            out_expanded_ids.push_back(tid);
            out_vis_map.push_back(-1);
        }
    }
    return img_idx == grids.size();
}

// ============================================================================
// VisionRocBlas Dynamic Loader & VisionFrontend Orchestrator (GPU Builds Only)
// ============================================================================
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

namespace {
constexpr int kRocOpNone      = 111;
constexpr int kRocOpTranspose = 112;
constexpr int kRocTypeF32R    = 151;
constexpr int kRocTypeBf16R   = 168;
constexpr int kRocAlgoStd     = 0;

using roc_create_fn  = int (*)(void**);
using roc_destroy_fn = int (*)(void*);
using roc_stream_fn  = int (*)(void*, hipStream_t);
using roc_gemm_ex_fn = int (*)(
    void*, int, int, int, int, int, const void*,
    const void*, int, int, const void*, int, int,
    const void*, const void*, int, int, void*, int, int,
    int, int, int32_t, uint32_t);
} // namespace

bool VisionRocBlas::init(hipStream_t stream) {
#ifdef __linux__
    static constexpr const char* kPaths[] = {
        "/opt/rocm/lib/librocblas.so.5", "librocblas.so.5",
        "/opt/rocm/lib/librocblas.so",   "librocblas.so"
    };
    for (const char* p : kPaths) {
        lib = ::dlopen(p, RTLD_LAZY | RTLD_LOCAL);
        if (lib) break;
    }
    if (!lib) return false;
    auto fn_create = reinterpret_cast<roc_create_fn>(::dlsym(lib, "rocblas_create_handle"));
    fn_destroy     = ::dlsym(lib, "rocblas_destroy_handle");
    auto fn_stream = reinterpret_cast<roc_stream_fn>(::dlsym(lib, "rocblas_set_stream"));
    fn_gemm_ex     = ::dlsym(lib, "rocblas_gemm_ex");
    if (!fn_create || !fn_destroy || !fn_stream || !fn_gemm_ex) return false;
    if (fn_create(&handle) != 0 || !handle) return false;
    if (fn_stream(handle, stream) != 0) { destroy(); return false; }
    return true;
#else
    (void)stream;
    return false;
#endif
}

void VisionRocBlas::destroy() {
    if (handle && fn_destroy) {
        (void)reinterpret_cast<roc_destroy_fn>(fn_destroy)(handle);
        handle = nullptr;
    }
    lib = nullptr;
    fn_destroy = nullptr;
    fn_gemm_ex = nullptr;
}

bool VisionRocBlas::gemm_bf16_nt(const void* A, const void* B, void* C,
                                 int M, int N, int K, bool out_f32) const {
    if (M <= 0 || N <= 0 || K <= 0 || !handle || !fn_gemm_ex) return false;
    const float alpha = 1.0f, beta = 0.0f;
    const int out_dt = out_f32 ? kRocTypeF32R : kRocTypeBf16R;
    auto fn = reinterpret_cast<roc_gemm_ex_fn>(fn_gemm_ex);
    return fn(handle, kRocOpTranspose, kRocOpNone, N, M, K, &alpha,
              B, kRocTypeBf16R, K, A, kRocTypeBf16R, K, &beta,
              C, out_dt, N, C, out_dt, N, kRocTypeF32R, kRocAlgoStd, 0, 0) == 0;
}

bool VisionRocBlas::gemm_bf16_nn_strided_c(const void* A, const void* B, void* C,
                                           int M, int N, int K, int ldc_rm) const {
    if (M <= 0 || N <= 0 || K <= 0 || !handle || !fn_gemm_ex) return false;
    const float alpha = 1.0f, beta = 0.0f;
    auto fn = reinterpret_cast<roc_gemm_ex_fn>(fn_gemm_ex);
    return fn(handle, kRocOpNone, kRocOpNone, N, M, K, &alpha,
              B, kRocTypeBf16R, N, A, kRocTypeBf16R, K, &beta,
              C, kRocTypeBf16R, ldc_rm, C, kRocTypeBf16R, ldc_rm,
              kRocTypeF32R, kRocAlgoStd, 0, 0) == 0;
}

VisionFrontend::VisionFrontend() = default;
VisionFrontend::~VisionFrontend() { shutdown(); }

bool VisionFrontend::init(const ModelManifest& manifest, int device_id, int max_size_param) {
    shutdown();
    manifest_ = manifest;
    if (!manifest.has_vision) return false;

    switch (manifest.family) {
        case ModelFamily::kNemoChonk: backend_ = create_pixtral_vision_backend(); break;
        case ModelFamily::kQwen4:     backend_ = create_qwen4_vision_backend();   break;
        case ModelFamily::kDsv41:     backend_ = create_dsv41_vision_backend();   break;
        default: return false;
    }
    if (!backend_ || !backend_->init(manifest, device_id, max_size_param)) {
        backend_.reset();
        return false;
    }
    return true;
}

void VisionFrontend::shutdown() {
    if (backend_) {
        backend_->shutdown();
        backend_.reset();
    }
    cache_.clear();
}

bool VisionFrontend::is_loaded() const {
    return backend_ && backend_->is_loaded();
}

VisionEncodeOutput VisionFrontend::encode_images(const std::vector<std::vector<uint8_t>>& raw_images) {
    VisionEncodeOutput out;
    if (raw_images.empty()) { out.ok = true; return out; }
    if (!is_loaded()) { out.error = "VisionFrontend is not initialized"; return out; }
    return backend_->encode_images(raw_images, cache_);
}

VisionEncodeOutput VisionFrontend::encode_pixtral_normalized_chw_bf16(
    const uint16_t* chw_bf16, int height, int width, VisionDebugDump* debug_out) {
    VisionEncodeOutput out;
    if (!is_loaded()) { out.error = "VisionFrontend is not initialized"; return out; }
    return backend_->encode_normalized_chw_bf16(chw_bf16, height, width, debug_out);
}

bool VisionFrontend::prepare_multimodal_prompt(
    const std::vector<int32_t>& unexpanded_ids,
    const std::vector<std::string>& image_urls,
    std::vector<int32_t>& out_prompt_ids,
    MultimodalInput& out_mm,
    std::string* err,
    bool allow_local_files)
{
    out_mm = MultimodalInput{};
    if (image_urls.empty()) {
        out_prompt_ids = unexpanded_ids;
        return true;
    }
    if (!is_loaded()) {
        if (err) *err = "Vision encoder is disabled or unavailable";
        return false;
    }

    std::vector<std::vector<uint8_t>> raw_imgs(image_urls.size());
    for (size_t i = 0; i < image_urls.size(); ++i) {
        std::string ierr;
        if (!decode_image_data_uri(image_urls[i], raw_imgs[i], &ierr, allow_local_files)) {
            if (err) *err = "Image #" + std::to_string(i) + ": " + ierr;
            return false;
        }
    }

    VisionEncodeOutput vout = encode_images(raw_imgs);
    if (!vout.ok) {
        if (err) *err = "Vision encode error: " + vout.error;
        return false;
    }

    bool exp_ok = false;
    if (manifest_.family == ModelFamily::kNemoChonk) {
        exp_ok = expand_pixtral_image_tokens(
            unexpanded_ids, vout.grids, vout.digests,
            out_prompt_ids, out_mm.vis_map, out_mm.image_spans,
            manifest_.image_token_id >= 0 ? manifest_.image_token_id : 10,
            manifest_.nemochonk.image_break_id,
            manifest_.nemochonk.image_end_id);
    } else if (manifest_.family == ModelFamily::kQwen4) {
        exp_ok = expand_qwen4_vision_tokens_and_mrope(
            unexpanded_ids, vout.grids, vout.digests,
            out_prompt_ids, out_mm.vis_map, out_mm.mrope_pos_3d, out_mm.mrope_delta,
            out_mm.image_spans,
            manifest_.image_token_id >= 0 ? manifest_.image_token_id : 248056);
    } else if (manifest_.family == ModelFamily::kDsv41) {
        exp_ok = expand_dsv41_image_tokens(
            unexpanded_ids, vout.grids, vout.digests,
            out_prompt_ids, out_mm.vis_map, out_mm.image_spans,
            manifest_.image_token_id >= 0 ? manifest_.image_token_id : 129264);
    }

    if (!exp_ok) {
        if (err) *err = "Image token placeholder expansion mismatch";
        return false;
    }
    out_mm.visual_embeds_bf16 = std::move(vout.merged_embeds_bf16);
    out_mm.mm_tag = compute_prefix_mm_tag(out_mm.image_spans, static_cast<int32_t>(out_prompt_ids.size()));
    return true;
}

#endif // __HIP_PLATFORM_AMD__ || __HIPCC__

} // namespace sybila
