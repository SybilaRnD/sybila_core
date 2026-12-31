#include "sybila/vision.hpp"
#include "sybila/ops.h"
#include "sybila/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

namespace sybila {

namespace {

inline size_t align_up(size_t n, size_t a) noexcept {
    return (n + a - 1) & ~(a - 1);
}

inline float f16_to_f32_cpu(uint16_t h) noexcept {
    uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float v = std::ldexp(static_cast<float>(m), -24);
            return s ? -v : v;
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

bool convert_tensor_to_bf16(const uint8_t* src, DType dt, uint16_t* dst, size_t elems) noexcept {
    if (dt == DType::kBF16) {
        std::memcpy(dst, src, elems * 2);
        return true;
    }
    if (dt == DType::kFP32) {
        const auto* fp = reinterpret_cast<const float*>(src);
        for (size_t i = 0; i < elems; ++i) dst[i] = f32_to_bf16_rne_cpu(fp[i]);
        return true;
    }
    if (dt == DType::kFP16) {
        const auto* hp = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < elems; ++i) dst[i] = f32_to_bf16_rne_cpu(f16_to_f32_cpu(hp[i]));
        return true;
    }
    return false;
}

struct HipDeviceGuard {
    int prev_dev   = -1;
    int target_dev = -1;
    bool ok        = false;

    explicit HipDeviceGuard(int dev) : target_dev(dev) {
        (void)hipGetDevice(&prev_dev);
        ok = (hipSetDevice(target_dev) == hipSuccess);
    }
    ~HipDeviceGuard() {
        if (prev_dev >= 0 && prev_dev != target_dev) {
            (void)hipSetDevice(prev_dev);
        }
    }
};

struct Dsv41BlockWeights {
    void* norm1_w = nullptr; // [1024]
    void* norm2_w = nullptr; // [1024]
    void* wqkv_w  = nullptr; // [3072, 1024]
    void* wqkv_b  = nullptr; // [3072]
    void* wo_w    = nullptr; // [1024, 1024]
    void* wo_b    = nullptr; // [1024]
    void* mlp_w1  = nullptr; // [5632, 1024] pre-stacked [gate; up]
    void* mlp_w2  = nullptr; // [1024, 2816]
};

struct Dsv41VisWeights {
    void*  base         = nullptr;
    size_t total_bytes  = 0;
    void*  patch_proj_w = nullptr; // [1024, 588]
    void*  patch_proj_b = nullptr; // [1024]
    void*  final_norm_w = nullptr; // [1024]
    Dsv41BlockWeights blocks[kDsv41VisDepth];
    void*  aligner_w1_w = nullptr; // [5120, 9216]
    void*  aligner_w1_b = nullptr; // [5120]
    void*  aligner_w2_w = nullptr; // [5120, 5120]
    void*  aligner_w2_b = nullptr; // [5120]

    // Learned delimiter vectors kept on host (30 KB) and spliced directly into cached embeds!
    std::vector<uint16_t> h_image_start;   // [5120]
    std::vector<uint16_t> h_image_end;     // [5120]
    std::vector<uint16_t> h_image_newline; // [5120]
};

struct Dsv41VisScratch {
    static constexpr int kSdpaQTile = 512;

    void*  base        = nullptr;
    size_t total_bytes = 0;
    int    cap_patches = 0;
    int    cap_merged  = 0;

    void*  d_h           = nullptr; // [N_p, 1024]
    void*  d_norm        = nullptr; // [N_p, 1024]
    void*  d_proj_out    = nullptr; // [N_p, 1024]
    float* d_cos         = nullptr; // [N_p, 32]
    float* d_sin         = nullptr; // [N_p, 32]

    void*  d_patches     = nullptr; // [N_p, 588]
    void*  d_qkv         = nullptr; // [N_p, 3072]
    float* d_sdpa_scores = nullptr; // [kSdpaQTile, cap_patches] FP32 (aliases d_qkv)
    void*  d_sdpa_probs  = nullptr; // [kSdpaQTile, cap_patches] BF16 (aliases d_qkv)
    void*  d_q           = nullptr; // [16, N_p, 64]
    void*  d_k           = nullptr; // [16, N_p, 64]
    void*  d_v           = nullptr; // [16, N_p, 64]
    void*  d_attn_out    = nullptr; // [N_p, 1024]
    void*  d_gate_up     = nullptr; // [N_p, 5632]
    void*  d_swiglu      = nullptr; // [N_p, 2816]
    void*  d_unfolded    = nullptr; // [N_m, 9216]
    void*  d_align_mid   = nullptr; // [N_m, 5120]
    void*  d_align_out   = nullptr; // [N_m, 5120]

    // Reusable pinned host staging buffers
    uint16_t* h_patches_pinned = nullptr;
    float*    h_cos_pinned     = nullptr;
    float*    h_sin_pinned     = nullptr;
    uint16_t* h_out_pinned     = nullptr;

    void release() {
        if (base)             { (void)hipFree(base);                 base = nullptr; }
        if (h_patches_pinned) { (void)hipHostFree(h_patches_pinned); h_patches_pinned = nullptr; }
        if (h_cos_pinned)     { (void)hipHostFree(h_cos_pinned);     h_cos_pinned = nullptr; }
        if (h_sin_pinned)     { (void)hipHostFree(h_sin_pinned);     h_sin_pinned = nullptr; }
        if (h_out_pinned)     { (void)hipHostFree(h_out_pinned);     h_out_pinned = nullptr; }
        *this = Dsv41VisScratch{};
    }

    bool allocate_once(int max_merged_tokens) {
        release();
        const int cap_m = std::max(max_merged_tokens, 64);
        const int cap_p = cap_m * (kDsv41VisDownsampleRatio * kDsv41VisDownsampleRatio);
        const size_t Np = static_cast<size_t>(cap_p);
        const size_t Nm = static_cast<size_t>(cap_m);

        auto layout = [&](uint8_t* ptr) -> size_t {
            size_t off = 0;
            auto take = [&](size_t bytes) -> void* {
                off = align_up(off, 256);
                void* p = ptr ? (ptr + off) : nullptr;
                off += bytes;
                return p;
            };
            d_h        = take(Np * kDsv41VisHiddenSize * 2);
            d_norm     = take(Np * kDsv41VisHiddenSize * 2);
            d_proj_out = take(Np * kDsv41VisHiddenSize * 2);
            d_cos      = static_cast<float*>(take(Np * (kDsv41VisHeadDim / 2) * sizeof(float)));
            d_sin      = static_cast<float*>(take(Np * (kDsv41VisHeadDim / 2) * sizeof(float)));

            off = align_up(off, 256);
            const size_t ws_base = off;

            size_t off_a = ws_base;
            d_patches = ptr ? (ptr + off_a) : nullptr;
            off_a += Np * kDsv41VisPatchDim * 2;

            size_t off_b = ws_base;
            auto take_b = [&](size_t bytes) -> void* {
                off_b = align_up(off_b, 256);
                void* p = ptr ? (ptr + off_b) : nullptr;
                off_b += bytes;
                return p;
            };
            const size_t qkv_bytes    = Np * (3 * kDsv41VisHiddenSize) * 2;
            const size_t sdpa_s_bytes = align_up(static_cast<size_t>(kSdpaQTile) * Np * sizeof(float), 256);
            const size_t sdpa_p_bytes = align_up(static_cast<size_t>(kSdpaQTile) * Np * sizeof(uint16_t), 256);
            uint8_t* b0 = static_cast<uint8_t*>(take_b(std::max(qkv_bytes, sdpa_s_bytes + sdpa_p_bytes)));
            d_qkv         = b0;
            d_sdpa_scores = reinterpret_cast<float*>(b0);
            d_sdpa_probs  = b0 ? (b0 + sdpa_s_bytes) : nullptr;
            d_q           = take_b(Np * kDsv41VisHiddenSize * 2);
            d_k           = take_b(Np * kDsv41VisHiddenSize * 2);
            d_v           = take_b(Np * kDsv41VisHiddenSize * 2);
            d_attn_out    = take_b(Np * kDsv41VisHiddenSize * 2);

            size_t off_c = ws_base;
            auto take_c = [&](size_t bytes) -> void* {
                off_c = align_up(off_c, 256);
                void* p = ptr ? (ptr + off_c) : nullptr;
                off_c += bytes;
                return p;
            };
            d_gate_up = take_c(Np * (2 * kDsv41VisIntermediateSize) * 2);
            d_swiglu  = take_c(Np * kDsv41VisIntermediateSize * 2);

            size_t off_d = ws_base;
            auto take_d = [&](size_t bytes) -> void* {
                off_d = align_up(off_d, 256);
                void* p = ptr ? (ptr + off_d) : nullptr;
                off_d += bytes;
                return p;
            };
            d_unfolded  = take_d(Nm * kDsv41VisAlignerInDim * 2);
            d_align_mid = take_d(Nm * kDsv41VisOutHiddenSize * 2);
            d_align_out = take_d(Nm * kDsv41VisOutHiddenSize * 2);

            return align_up(std::max({off_a, off_b, off_c, off_d}), 256);
        };

        const size_t bytes = layout(nullptr);
        void* raw = nullptr;
        if (hipMalloc(&raw, bytes) != hipSuccess || !raw) {
            std::fprintf(stderr, "[sybila_dsv41_vit] ERROR: hipMalloc(scratch %.1f MiB) failed\n",
                         static_cast<double>(bytes) / (1024.0 * 1024.0));
            return false;
        }
        base        = raw;
        total_bytes = bytes;
        cap_patches = cap_p;
        cap_merged  = cap_m;
        (void)layout(static_cast<uint8_t*>(raw));

        if (hipHostMalloc(reinterpret_cast<void**>(&h_patches_pinned),
                          Np * kDsv41VisPatchDim * sizeof(uint16_t), hipHostMallocDefault) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&h_cos_pinned),
                          Np * (kDsv41VisHeadDim / 2) * sizeof(float), hipHostMallocDefault) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&h_sin_pinned),
                          Np * (kDsv41VisHeadDim / 2) * sizeof(float), hipHostMallocDefault) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&h_out_pinned),
                          Nm * kDsv41VisOutHiddenSize * sizeof(uint16_t), hipHostMallocDefault) != hipSuccess) {
            std::fprintf(stderr, "[sybila_dsv41_vit] ERROR: hipHostMalloc pinned staging failed\n");
            release();
            return false;
        }
        return true;
    }
};

void preprocess_dsv41_rgb_to_patches(
    const uint8_t* src_rgb, int src_w, int src_h,
    const VisionImageGrid& grid,
    std::vector<uint16_t>& out_patches_bf16)
{
    const int dst_h = grid.grid_h * kDsv41VisPatchSize;
    const int dst_w = grid.grid_w * kDsv41VisPatchSize;

    // Official ImageOps.pad(..., (dst_w, dst_h), color=(127, 127, 127)):
    // aspect-preserving bicubic fit inside (dst_w, dst_h), centered on RGB(127, 127, 127) canvas.
    int fit_w = dst_w;
    int fit_h = dst_h;
    if (src_w > 0 && src_h > 0) {
        const double sx = static_cast<double>(dst_w) / static_cast<double>(src_w);
        const double sy = static_cast<double>(dst_h) / static_cast<double>(src_h);
        if (sx <= sy) {
            fit_w = dst_w;
            fit_h = std::clamp(static_cast<int>(std::lround(static_cast<double>(src_h) * sx)), 1, dst_h);
        } else {
            fit_h = dst_h;
            fit_w = std::clamp(static_cast<int>(std::lround(static_cast<double>(src_w) * sy)), 1, dst_w);
        }
    }

    std::vector<float> resized_rgb;
    resize_rgb_bicubic_pil(src_rgb, src_w, src_h, resized_rgb, fit_w, fit_h);

    std::vector<float> canvas_rgb;
    const float* img_rgb = nullptr;
    if (fit_w == dst_w && fit_h == dst_h) {
        img_rgb = resized_rgb.data();
    } else {
        canvas_rgb.assign(static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w) * 3u, 127.0f);
        const int pad_x = (dst_w - fit_w) / 2;
        const int pad_y = (dst_h - fit_h) / 2;
        for (int y = 0; y < fit_h; ++y) {
            const float* srow = resized_rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(fit_w) * 3u;
            float* drow = canvas_rgb.data() +
                (static_cast<size_t>(pad_y + y) * static_cast<size_t>(dst_w) + static_cast<size_t>(pad_x)) * 3u;
            std::memcpy(drow, srow, static_cast<size_t>(fit_w) * 3u * sizeof(float));
        }
        img_rgb = canvas_rgb.data();
    }

    const size_t np = static_cast<size_t>(grid.patch_tokens());
    const size_t pp = static_cast<size_t>(kDsv41VisPatchSize) * kDsv41VisPatchSize;
    out_patches_bf16.resize(np * kDsv41VisPatchDim);

    constexpr float kInv255 = 1.0f / 255.0f;
    for (int pr = 0; pr < grid.grid_h; ++pr) {
        for (int pc = 0; pc < grid.grid_w; ++pc) {
            uint16_t* dst = out_patches_bf16.data() +
                            (static_cast<size_t>(pr) * static_cast<size_t>(grid.grid_w) +
                             static_cast<size_t>(pc)) * kDsv41VisPatchDim;
            for (int dy = 0; dy < kDsv41VisPatchSize; ++dy) {
                const float* row = img_rgb +
                    static_cast<size_t>(pr * kDsv41VisPatchSize + dy) * static_cast<size_t>(dst_w) * 3;
                for (int dx = 0; dx < kDsv41VisPatchSize; ++dx) {
                    const float* px = row + static_cast<size_t>(pc * kDsv41VisPatchSize + dx) * 3;
                    const size_t pix_off = static_cast<size_t>(dy) * kDsv41VisPatchSize + static_cast<size_t>(dx);
                    // DSV4.1 mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]
                    dst[0 * pp + pix_off] = f32_to_bf16_rne_cpu((px[0] * kInv255 - 0.5f) * 2.0f);
                    dst[1 * pp + pix_off] = f32_to_bf16_rne_cpu((px[1] * kInv255 - 0.5f) * 2.0f);
                    dst[2 * pp + pix_off] = f32_to_bf16_rne_cpu((px[2] * kInv255 - 0.5f) * 2.0f);
                }
            }
        }
    }
}

class Dsv41VisionBackend final : public IVisionBackend {
public:
    Dsv41VisionBackend() {
        for (int i = 0; i < 16; ++i) {
            inv_freq_[i] = 1.0 / std::pow(kDsv41VisRopeTheta, (2.0 * static_cast<double>(i)) / 32.0);
        }
    }

    ~Dsv41VisionBackend() override { shutdown(); }

    ModelFamily family() const override { return ModelFamily::kDsv41; }

    bool is_loaded() const override {
        std::lock_guard<std::mutex> lk(mu_);
        return loaded_;
    }

    void shutdown() override {
        std::lock_guard<std::mutex> lk(mu_);
        cleanup_locked();
    }

    bool init(const ModelManifest& manifest, int device_id, int max_size_param) override {
        std::lock_guard<std::mutex> lk(mu_);
        cleanup_locked();

        const auto t0 = std::chrono::steady_clock::now();
        device_id_        = device_id;
        max_image_tokens_ = std::max(1, max_size_param > 0 ? max_size_param : manifest.dsv41.vision_max_tokens);
        min_pixels_       = std::max(0, manifest.dsv41.vision_min_pixels);

        HipDeviceGuard guard(device_id_);
        if (!guard.ok) {
            std::fprintf(stderr, "[sybila_dsv41_vit] ERROR: hipSetDevice(%d) failed\n", device_id_);
            return false;
        }
        if (hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking) != hipSuccess) {
            std::fprintf(stderr, "[sybila_dsv41_vit] ERROR: hipStreamCreateWithFlags failed\n");
            return false;
        }
        if (!rocblas_.init(stream_)) {
            std::fprintf(stderr, "[sybila_dsv41_vit] ERROR: VisionRocBlas::init failed\n");
            cleanup_locked();
            return false;
        }

        // 1. Register all 263 GPU vision tensors (+ 3 host-resident learned delimiters = 266 total!)
        struct Spec { std::string name; void** dst_ptr; size_t elems; size_t byte_off; };
        std::vector<Spec> specs;
        specs.reserve(264);
        auto add = [&](std::string name, void** ptr, size_t elems) {
            specs.push_back(Spec{std::move(name), ptr, elems, 0});
        };

        add("vision.patch_embed.proj.weight", &w_.patch_proj_w, static_cast<size_t>(kDsv41VisHiddenSize) * kDsv41VisPatchDim);
        add("vision.patch_embed.proj.bias",   &w_.patch_proj_b, static_cast<size_t>(kDsv41VisHiddenSize));
        add("vision.norm.weight",             &w_.final_norm_w, static_cast<size_t>(kDsv41VisHiddenSize));
        for (int l = 0; l < kDsv41VisDepth; ++l) {
            const std::string p = "vision.blocks." + std::to_string(l) + ".";
            auto& b = w_.blocks[l];
            add(p + "norm1.weight",     &b.norm1_w, static_cast<size_t>(kDsv41VisHiddenSize));
            add(p + "norm2.weight",     &b.norm2_w, static_cast<size_t>(kDsv41VisHiddenSize));
            add(p + "attn.wqkv.weight", &b.wqkv_w,  static_cast<size_t>(3 * kDsv41VisHiddenSize) * kDsv41VisHiddenSize);
            add(p + "attn.wqkv.bias",   &b.wqkv_b,  static_cast<size_t>(3 * kDsv41VisHiddenSize));
            add(p + "attn.wo.weight",   &b.wo_w,    static_cast<size_t>(kDsv41VisHiddenSize) * kDsv41VisHiddenSize);
            add(p + "attn.wo.bias",     &b.wo_b,    static_cast<size_t>(kDsv41VisHiddenSize));
            add(p + "mlp.w1.weight",    &b.mlp_w1,  static_cast<size_t>(2 * kDsv41VisIntermediateSize) * kDsv41VisHiddenSize);
            add(p + "mlp.w2.weight",    &b.mlp_w2,  static_cast<size_t>(kDsv41VisHiddenSize) * kDsv41VisIntermediateSize);
        }
        add("aligner.w1.weight", &w_.aligner_w1_w, static_cast<size_t>(kDsv41VisOutHiddenSize) * kDsv41VisAlignerInDim);
        add("aligner.w1.bias",   &w_.aligner_w1_b, static_cast<size_t>(kDsv41VisOutHiddenSize));
        add("aligner.w2.weight", &w_.aligner_w2_w, static_cast<size_t>(kDsv41VisOutHiddenSize) * kDsv41VisOutHiddenSize);
        add("aligner.w2.bias",   &w_.aligner_w2_b, static_cast<size_t>(kDsv41VisOutHiddenSize));

        SafetensorsIndex st;
        std::string st_err;
        if (!st.open(manifest.model_dir, &st_err)) {
            std::fprintf(stderr, "[sybila_dsv41_vit] ERROR: SafetensorsIndex::open failed: %s\n", st_err.c_str());
            cleanup_locked();
            return false;
        }

        // Load learned delimiter vectors onto host (5120 BF16 each)
        auto load_host_delim = [&](const char* name, std::vector<uint16_t>& dst) -> bool {
            const SafetensorEntry* e = st.find(name);
            if (!e) {
                std::fprintf(stderr, "[sybila_dsv41_vit] ERROR: missing delimiter tensor %s\n", name);
                return false;
            }
            const size_t eb = dtype_elem_bytes(e->dtype);
            if ((e->dtype != DType::kBF16 && e->dtype != DType::kFP32 && e->dtype != DType::kFP16) ||
                e->byte_size != static_cast<size_t>(kDsv41VisOutHiddenSize) * eb) {
                std::fprintf(stderr, "[sybila_dsv41_vit] ERROR: delimiter %s shape/dtype mismatch\n", name);
                return false;
            }
            std::vector<uint8_t> raw;
            if (!st.read_tensor_host(name, raw, &st_err)) return false;
            dst.resize(kDsv41VisOutHiddenSize);
            return convert_tensor_to_bf16(raw.data(), e->dtype, dst.data(), kDsv41VisOutHiddenSize);
        };
        if (!load_host_delim("image_start", w_.h_image_start) ||
            !load_host_delim("image_end", w_.h_image_end) ||
            !load_host_delim("image_newline", w_.h_image_newline)) {
            cleanup_locked();
            return false;
        }

        size_t total_w_bytes = 0;
        std::vector<const SafetensorEntry*> entries(specs.size(), nullptr);
        for (size_t i = 0; i < specs.size(); ++i) {
            const SafetensorEntry* e = st.find(specs[i].name);
            if (!e) {
                std::fprintf(stderr, "[sybila_dsv41_vit] ERROR: missing tensor %s\n", specs[i].name.c_str());
                cleanup_locked();
                return false;
            }
            const size_t eb = dtype_elem_bytes(e->dtype);
            if ((e->dtype != DType::kBF16 && e->dtype != DType::kFP32 && e->dtype != DType::kFP16) ||
                e->byte_size != specs[i].elems * eb) {
                std::fprintf(stderr, "[sybila_dsv41_vit] ERROR: shape/dtype mismatch for %s\n", specs[i].name.c_str());
                cleanup_locked();
                return false;
            }
            entries[i] = e;
            total_w_bytes = align_up(total_w_bytes, 256);
            specs[i].byte_off = total_w_bytes;
            total_w_bytes += specs[i].elems * sizeof(uint16_t);
        }
        w_.total_bytes = align_up(total_w_bytes, 256);
        if (hipMalloc(&w_.base, w_.total_bytes) != hipSuccess || !w_.base) {
            std::fprintf(stderr, "[sybila_dsv41_vit] ERROR: hipMalloc(weights %.1f MiB) failed\n",
                         static_cast<double>(w_.total_bytes) / (1024.0 * 1024.0));
            cleanup_locked();
            return false;
        }
        uint8_t* base_u8 = static_cast<uint8_t*>(w_.base);
        for (auto& sp : specs) *sp.dst_ptr = base_u8 + sp.byte_off;

        std::vector<size_t> order(specs.size());
        for (size_t i = 0; i < specs.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (entries[a]->shard_idx != entries[b]->shard_idx) return entries[a]->shard_idx < entries[b]->shard_idx;
            return entries[a]->file_offset < entries[b]->file_offset;
        });

        size_t max_dst_bytes = 0;
        for (const auto& sp : specs) {
            max_dst_bytes = std::max(max_dst_bytes, sp.elems * sizeof(uint16_t));
        }
        const size_t kStageBytes = std::max<size_t>(64ULL * 1024ULL * 1024ULL, align_up(max_dst_bytes, 4096));
        uint8_t* pinned_stage = nullptr;
        if (hipHostMalloc(reinterpret_cast<void**>(&pinned_stage), kStageBytes, hipHostMallocDefault) != hipSuccess ||
            !pinned_stage) {
            std::fprintf(stderr, "[sybila_dsv41_vit] ERROR: hipHostMalloc(%.1f MiB) failed\n",
                         static_cast<double>(kStageBytes) / (1024.0 * 1024.0));
            cleanup_locked();
            return false;
        }
        std::vector<uint8_t> raw_conv_buf;
        size_t stage_off = 0;
        bool io_ok = true;
        for (size_t idx : order) {
            const auto& sp = specs[idx];
            const auto* e  = entries[idx];
            const size_t dst_bytes = sp.elems * sizeof(uint16_t);
            if (dst_bytes > kStageBytes) { io_ok = false; break; }
            if (stage_off + dst_bytes > kStageBytes) {
                if (hipStreamSynchronize(stream_) != hipSuccess) { io_ok = false; break; }
                stage_off = 0;
            }
            uint8_t* stage_dst = pinned_stage + stage_off;
            if (e->dtype == DType::kBF16) {
                if (!st.read_slice(sp.name, 0, dst_bytes, stage_dst, &st_err)) { io_ok = false; break; }
            } else {
                raw_conv_buf.resize(static_cast<size_t>(e->byte_size));
                if (!st.read_slice(sp.name, 0, e->byte_size, raw_conv_buf.data(), &st_err) ||
                    !convert_tensor_to_bf16(raw_conv_buf.data(), e->dtype,
                                            reinterpret_cast<uint16_t*>(stage_dst), sp.elems)) {
                    io_ok = false;
                    break;
                }
            }
            if (hipMemcpyAsync(*sp.dst_ptr, stage_dst, dst_bytes, hipMemcpyHostToDevice, stream_) != hipSuccess) {
                io_ok = false;
                break;
            }
            stage_off = align_up(stage_off + dst_bytes, 256);
        }
        if (hipStreamSynchronize(stream_) != hipSuccess) io_ok = false;
        (void)hipHostFree(pinned_stage);
        if (!io_ok) {
            std::fprintf(stderr, "[sybila_dsv41_vit] ERROR: weight load failed: %s\n", st_err.c_str());
            cleanup_locked();
            return false;
        }

        // 2. PRE-ALLOCATE VisionScratch ONCE for max_image_tokens_ (0 runtime hipMalloc!)
        if (!scratch_.allocate_once(max_image_tokens_)) {
            cleanup_locked();
            return false;
        }

        loaded_ = true;
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
            "[sybila_dsv41_vit] Loaded %zu+3 tensors (%.1f MiB weights + %.1f MiB pre-alloc scratch) on GPU %d in %.1f ms (max_toks=%d)\n",
            specs.size(),
            static_cast<double>(w_.total_bytes) / (1024.0 * 1024.0),
            static_cast<double>(scratch_.total_bytes) / (1024.0 * 1024.0),
            device_id_, ms, max_image_tokens_);
        return true;
    }

    VisionEncodeOutput encode_images(
        const std::vector<std::vector<uint8_t>>& raw_images,
        VisionEmbeddingCache& cache) override
    {
        VisionEncodeOutput out;
        if (raw_images.empty()) { out.ok = true; return out; }

        int max_toks = kDsv41VisMaxImageTokens;
        int min_px   = kDsv41VisMinPixels;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!loaded_) { out.error = "DSV4.1 vision encoder not loaded"; return out; }
            max_toks = max_image_tokens_;
            min_px   = min_pixels_;
        }

        struct WorkItem {
            Digest256       digest = kZeroDigest256;
            VisionCacheKey  ckey;
            VisionImageGrid grid;
            std::shared_ptr<const VisionCacheValue> hit;
            std::vector<uint16_t> patches_bf16;
        };
        std::vector<WorkItem> work(raw_images.size());

        // Phase 1 (LOCK-FREE CPU): 256-bit hash + 64-slot shared LRU lookup
        bool any_miss = false;
        for (size_t i = 0; i < raw_images.size(); ++i) {
            if (raw_images[i].empty()) {
                out.error = "Empty raw image buffer at index " + std::to_string(i);
                return out;
            }
            work[i].digest = compute_digest_256(raw_images[i].data(), raw_images[i].size(), 0x4453563431ULL);
            work[i].ckey   = VisionCacheKey{work[i].digest, ModelFamily::kDsv41, max_toks};
            work[i].hit    = cache.get(work[i].ckey);
            if (work[i].hit) {
                work[i].grid = work[i].hit->grid;
                out.cache_hits += 1;
            } else {
                any_miss = true;
            }
        }

        // Phase 2 (LOCK-FREE CPU outside GPU mutex): decode + resize + normalize + pack
        if (any_miss) {
            std::vector<uint8_t> rgb;
            for (size_t i = 0; i < work.size(); ++i) {
                if (work[i].hit) continue;
                int w = 0, h = 0;
                std::string derr;
                if (!decode_raw_image_to_rgb(raw_images[i], rgb, w, h, &derr)) {
                    out.error = "Image #" + std::to_string(i) + ": " + derr;
                    return out;
                }
                if (!compute_dsv41_resized_grid(w, h, max_toks, min_px, work[i].grid, &derr)) {
                    out.error = "Image #" + std::to_string(i) + ": " + derr;
                    return out;
                }
                preprocess_dsv41_rgb_to_patches(rgb.data(), w, h, work[i].grid, work[i].patches_bf16);
            }
        }

        // Phase 3 (UNDER GPU LOCK): Strictly 1-image-at-a-time deterministic forward + delimiter splice
        if (any_miss) {
            std::lock_guard<std::mutex> lk(mu_);
            if (!loaded_) { out.error = "DSV4.1 vision encoder unloaded concurrently"; return out; }
            HipDeviceGuard guard(device_id_);
            if (!guard.ok) { out.error = "hipSetDevice failed"; return out; }

            for (size_t i = 0; i < work.size(); ++i) {
                if (work[i].hit) continue;
                if (auto h2 = cache.get(work[i].ckey)) {
                    work[i].hit  = std::move(h2);
                    work[i].grid = work[i].hit->grid;
                    out.cache_hits += 1;
                    continue;
                }
                std::vector<uint16_t> spliced_embeds;
                if (!run_single_image_gpu_locked(work[i].patches_bf16.data(), work[i].grid,
                                                 spliced_embeds, out.error)) {
                    return out;
                }
                cache.put(work[i].ckey, work[i].grid, std::move(spliced_embeds));
                work[i].hit = cache.get(work[i].ckey);
                if (!work[i].hit) {
                    out.error = "Internal vision cache error";
                    return out;
                }
            }
        }

        out.grids.reserve(work.size());
        out.digests.reserve(work.size());
        for (const auto& item : work) {
            out.grids.push_back(item.grid);
            out.digests.push_back(item.digest);
            out.merged_embeds_bf16.insert(out.merged_embeds_bf16.end(),
                                          item.hit->embeds_bf16.begin(), item.hit->embeds_bf16.end());
        }
        out.ok = true;
        return out;
    }

private:
    mutable std::mutex mu_;
    bool            loaded_           = false;
    int             device_id_        = 0;
    int             max_image_tokens_ = kDsv41VisMaxImageTokens;
    int             min_pixels_       = kDsv41VisMinPixels;
    double          inv_freq_[16]     = {};
    hipStream_t     stream_           = nullptr;
    VisionRocBlas   rocblas_;
    Dsv41VisWeights w_;
    Dsv41VisScratch scratch_;

    void cleanup_locked() {
        HipDeviceGuard guard(device_id_);
        if (stream_) (void)hipStreamSynchronize(stream_);
        rocblas_.destroy();
        scratch_.release();
        if (w_.base) { (void)hipFree(w_.base); w_.base = nullptr; }
        w_ = Dsv41VisWeights{};
        if (stream_) { (void)hipStreamDestroy(stream_); stream_ = nullptr; }
        loaded_ = false;
    }

    bool run_single_image_gpu_locked(
        const uint16_t* patches_bf16,
        const VisionImageGrid& grid,
        std::vector<uint16_t>& out_spliced_bf16,
        std::string& err)
    {
        const int n_patches = grid.patch_tokens();
        const int n_merged  = grid.merged_tokens();
        if (n_patches <= 0 || n_merged <= 0 ||
            n_patches > scratch_.cap_patches || n_merged > scratch_.cap_merged) {
            err = "DSV4.1 image patch count exceeds pre-allocated VisionScratch";
            return false;
        }

        // Fill pinned patches + 2D NeoX half-split RoPE [N_p, 32] = [H(16), W(16)]
        std::memcpy(scratch_.h_patches_pinned, patches_bf16,
                    static_cast<size_t>(n_patches) * kDsv41VisPatchDim * sizeof(uint16_t));
        for (int r = 0; r < grid.grid_h; ++r) {
            for (int c = 0; c < grid.grid_w; ++c) {
                const size_t tok = static_cast<size_t>(r) * static_cast<size_t>(grid.grid_w) + static_cast<size_t>(c);
                float* cr = scratch_.h_cos_pinned + tok * 32;
                float* sr = scratch_.h_sin_pinned + tok * 32;
                for (int i = 0; i < 16; ++i) {
                    const double ah = static_cast<double>(r) * inv_freq_[i];
                    const double aw = static_cast<double>(c) * inv_freq_[i];
                    cr[i]      = static_cast<float>(std::cos(ah));
                    sr[i]      = static_cast<float>(std::sin(ah));
                    cr[16 + i] = static_cast<float>(std::cos(aw));
                    sr[16 + i] = static_cast<float>(std::sin(aw));
                }
            }
        }

        hipStream_t s = stream_;
        if (hipMemcpyAsync(scratch_.d_patches, scratch_.h_patches_pinned,
                           static_cast<size_t>(n_patches) * kDsv41VisPatchDim * sizeof(uint16_t),
                           hipMemcpyHostToDevice, s) != hipSuccess ||
            hipMemcpyAsync(scratch_.d_cos, scratch_.h_cos_pinned,
                           static_cast<size_t>(n_patches) * 32 * sizeof(float),
                           hipMemcpyHostToDevice, s) != hipSuccess ||
            hipMemcpyAsync(scratch_.d_sin, scratch_.h_sin_pinned,
                           static_cast<size_t>(n_patches) * 32 * sizeof(float),
                           hipMemcpyHostToDevice, s) != hipSuccess) {
            err = "H2D copy failed in Dsv41VisionBackend";
            (void)hipStreamSynchronize(s);
            return false;
        }

        // PatchEmbed + bias
        if (!rocblas_.gemm_bf16_nt(scratch_.d_patches, w_.patch_proj_w, scratch_.d_h,
                                   n_patches, kDsv41VisHiddenSize, kDsv41VisPatchDim)) {
            err = "DSV4.1 patch_proj GEMM failed";
            (void)hipStreamSynchronize(s);
            return false;
        }
        sybila_vision_bias_residual_bf16(
            scratch_.d_h, w_.patch_proj_b, nullptr, scratch_.d_h,
            n_patches, kDsv41VisHiddenSize, s);

        // 32 DSV4.1 ViT Blocks
        constexpr float kAttnScale = 0.125f; // 64^-0.5
        for (int l = 0; l < kDsv41VisDepth; ++l) {
            const auto& blk = w_.blocks[l];

            sybila_vision_rmsnorm_bf16(
                scratch_.d_h, blk.norm1_w, scratch_.d_norm,
                n_patches, kDsv41VisHiddenSize, kDsv41VisRmsNormEps, s);

            if (!rocblas_.gemm_bf16_nt(scratch_.d_norm, blk.wqkv_w, scratch_.d_qkv,
                                       n_patches, 3 * kDsv41VisHiddenSize, kDsv41VisHiddenSize)) {
                err = "DSV4.1 wqkv GEMM failed";
                (void)hipStreamSynchronize(s);
                return false;
            }
            sybila_vision_qkv_rope_split_bf16(
                scratch_.d_qkv, blk.wqkv_b, scratch_.d_cos, scratch_.d_sin,
                scratch_.d_q, scratch_.d_k, scratch_.d_v,
                n_patches, kDsv41VisNumHeads, kDsv41VisHeadDim, /*rope_mode=*/2, s);

            if (n_patches <= 512) {
                sybila_vision_sdpa_varlen_bf16(
                    scratch_.d_q, scratch_.d_k, scratch_.d_v, scratch_.d_attn_out,
                    nullptr, 1, n_patches, kDsv41VisNumHeads, kDsv41VisHeadDim, kAttnScale, s);
            } else {
                const auto* q_base = static_cast<const uint16_t*>(scratch_.d_q);
                const auto* k_base = static_cast<const uint16_t*>(scratch_.d_k);
                const auto* v_base = static_cast<const uint16_t*>(scratch_.d_v);
                auto*       o_base = static_cast<uint16_t*>(scratch_.d_attn_out);
                const size_t head_elems = static_cast<size_t>(n_patches) * kDsv41VisHeadDim;
                for (int h = 0; h < kDsv41VisNumHeads; ++h) {
                    const uint16_t* Qh = q_base + static_cast<size_t>(h) * head_elems;
                    const uint16_t* Kh = k_base + static_cast<size_t>(h) * head_elems;
                    const uint16_t* Vh = v_base + static_cast<size_t>(h) * head_elems;
                    for (int q0 = 0; q0 < n_patches; q0 += Dsv41VisScratch::kSdpaQTile) {
                        const int bq = std::min(Dsv41VisScratch::kSdpaQTile, n_patches - q0);
                        if (!rocblas_.gemm_bf16_nt(
                                Qh + static_cast<size_t>(q0) * kDsv41VisHeadDim,
                                Kh, scratch_.d_sdpa_scores, bq, n_patches, kDsv41VisHeadDim, true)) {
                            err = "DSV4.1 SDPA QK^T GEMM failed";
                            (void)hipStreamSynchronize(s);
                            return false;
                        }
                        sybila_vision_softmax_scale_f32_to_bf16(
                            scratch_.d_sdpa_scores, scratch_.d_sdpa_probs, bq, n_patches, kAttnScale, s);
                        if (!rocblas_.gemm_bf16_nn_strided_c(
                                scratch_.d_sdpa_probs, Vh,
                                o_base + static_cast<size_t>(q0) * kDsv41VisHiddenSize + h * kDsv41VisHeadDim,
                                bq, kDsv41VisHeadDim, n_patches, kDsv41VisHiddenSize)) {
                            err = "DSV4.1 SDPA PV GEMM failed";
                            (void)hipStreamSynchronize(s);
                            return false;
                        }
                    }
                }
            }

            if (!rocblas_.gemm_bf16_nt(scratch_.d_attn_out, blk.wo_w, scratch_.d_proj_out,
                                       n_patches, kDsv41VisHiddenSize, kDsv41VisHiddenSize)) {
                err = "DSV4.1 wo GEMM failed";
                (void)hipStreamSynchronize(s);
                return false;
            }
            sybila_vision_bias_residual_bf16(
                scratch_.d_proj_out, blk.wo_b, scratch_.d_h, scratch_.d_h,
                n_patches, kDsv41VisHiddenSize, s);

            // SwiGLU MLP (w1 is pre-stacked [5632, 1024])
            sybila_vision_rmsnorm_bf16(
                scratch_.d_h, blk.norm2_w, scratch_.d_norm,
                n_patches, kDsv41VisHiddenSize, kDsv41VisRmsNormEps, s);
            if (!rocblas_.gemm_bf16_nt(scratch_.d_norm, blk.mlp_w1, scratch_.d_gate_up,
                                       n_patches, 2 * kDsv41VisIntermediateSize, kDsv41VisHiddenSize)) {
                err = "DSV4.1 mlp.w1 GEMM failed";
                (void)hipStreamSynchronize(s);
                return false;
            }
            sybila_vision_swiglu_bf16(
                scratch_.d_gate_up, scratch_.d_swiglu, n_patches, kDsv41VisIntermediateSize, s);
            if (!rocblas_.gemm_bf16_nt(scratch_.d_swiglu, blk.mlp_w2, scratch_.d_proj_out,
                                       n_patches, kDsv41VisHiddenSize, kDsv41VisIntermediateSize)) {
                err = "DSV4.1 mlp.w2 GEMM failed";
                (void)hipStreamSynchronize(s);
                return false;
            }
            sybila_vision_bias_residual_bf16(
                scratch_.d_proj_out, nullptr, scratch_.d_h, scratch_.d_h,
                n_patches, kDsv41VisHiddenSize, s);
        }

        // Final ViT norm -> 3x3 Channel-Major Aligner Unfold -> w1 + exact erf GELU -> w2 + bias
        sybila_vision_rmsnorm_bf16(
            scratch_.d_h, w_.final_norm_w, scratch_.d_norm,
            n_patches, kDsv41VisHiddenSize, kDsv41VisRmsNormEps, s);
        sybila_vision_aligner_unfold_3x3_bf16(
            scratch_.d_norm, scratch_.d_unfolded, grid.grid_h, grid.grid_w, kDsv41VisHiddenSize, s);
        if (!rocblas_.gemm_bf16_nt(scratch_.d_unfolded, w_.aligner_w1_w, scratch_.d_align_mid,
                                   n_merged, kDsv41VisOutHiddenSize, kDsv41VisAlignerInDim)) {
            err = "DSV4.1 aligner.w1 GEMM failed";
            (void)hipStreamSynchronize(s);
            return false;
        }
        sybila_vision_bias_gelu_bf16(
            scratch_.d_align_mid, w_.aligner_w1_b, scratch_.d_align_mid,
            n_merged, kDsv41VisOutHiddenSize, /*gelu_mode=*/1, s);
        if (!rocblas_.gemm_bf16_nt(scratch_.d_align_mid, w_.aligner_w2_w, scratch_.d_align_out,
                                   n_merged, kDsv41VisOutHiddenSize, kDsv41VisOutHiddenSize)) {
            err = "DSV4.1 aligner.w2 GEMM failed";
            (void)hipStreamSynchronize(s);
            return false;
        }
        sybila_vision_bias_residual_bf16(
            scratch_.d_align_out, w_.aligner_w2_b, nullptr, scratch_.d_align_out,
            n_merged, kDsv41VisOutHiddenSize, s);

        const size_t align_elems = static_cast<size_t>(n_merged) * kDsv41VisOutHiddenSize;
        if (hipMemcpyAsync(scratch_.h_out_pinned, scratch_.d_align_out,
                           align_elems * sizeof(uint16_t), hipMemcpyDeviceToHost, s) != hipSuccess) {
            err = "D2H copy failed in Dsv41VisionBackend";
            (void)hipStreamSynchronize(s);
            return false;
        }
        hipError_t sync_err = hipStreamSynchronize(s);
        if (sync_err != hipSuccess) {
            err = std::string("DSV4.1 vision HIP sync error: ") + hipGetErrorString(sync_err);
            return false;
        }

        // Splice learned [IMAGE_START, (IMAGE*w, IMAGE_NEWLINE)*h, IMAGE_END] rows so the
        // unified MultimodalInput.visual_embeds_bf16 + vis_map contract works identically!
        const int total_rows = grid.dsv41_seq_tokens();
        constexpr size_t kRowElems = kDsv41VisOutHiddenSize;
        constexpr size_t kRowBytes = kRowElems * sizeof(uint16_t);
        out_spliced_bf16.resize(static_cast<size_t>(total_rows) * kRowElems);

        uint16_t* dst = out_spliced_bf16.data();
        std::memcpy(dst, w_.h_image_start.data(), kRowBytes);
        dst += kRowElems;

        int img_row = 0;
        for (int r = 0; r < grid.merged_h; ++r) {
            const size_t run_rows = static_cast<size_t>(grid.merged_w);
            std::memcpy(dst,
                        scratch_.h_out_pinned + static_cast<size_t>(img_row) * kRowElems,
                        run_rows * kRowBytes);
            dst += run_rows * kRowElems;
            img_row += grid.merged_w;
            std::memcpy(dst, w_.h_image_newline.data(), kRowBytes);
            dst += kRowElems;
        }
        std::memcpy(dst, w_.h_image_end.data(), kRowBytes);
        return true;
    }
};

} // namespace

std::unique_ptr<IVisionBackend> create_dsv41_vision_backend() {
    return std::make_unique<Dsv41VisionBackend>();
}

} // namespace sybila
