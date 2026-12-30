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
#include <unordered_map>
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

struct Qwen4BlockWeights {
    void* norm1_w = nullptr; // [1152]
    void* norm1_b = nullptr; // [1152]
    void* qkv_w   = nullptr; // [3456, 1152]
    void* qkv_b   = nullptr; // [3456]
    void* proj_w  = nullptr; // [1152, 1152]
    void* proj_b  = nullptr; // [1152]
    void* norm2_w = nullptr; // [1152]
    void* norm2_b = nullptr; // [1152]
    void* fc1_w   = nullptr; // [4304, 1152]
    void* fc1_b   = nullptr; // [4304]
    void* fc2_w   = nullptr; // [1152, 4304]
    void* fc2_b   = nullptr; // [1152]
};

struct Qwen4VisWeights {
    void*  base          = nullptr;
    size_t total_bytes   = 0;
    void*  patch_proj_w  = nullptr; // [1152, 1536]
    void*  patch_proj_b  = nullptr; // [1152]
    void*  pos_embed_w   = nullptr; // [2304, 1152]
    Qwen4BlockWeights blocks[kQwen4VisDepth];
    void*  merger_norm_w = nullptr; // [1152]
    void*  merger_norm_b = nullptr; // [1152]
    void*  merger_fc1_w  = nullptr; // [4608, 4608]
    void*  merger_fc1_b  = nullptr; // [4608]
    void*  merger_fc2_w  = nullptr; // [2048, 4608]
    void*  merger_fc2_b  = nullptr; // [2048]
};

// Pre-allocated ONCE in init() BEFORE engine.init() — fixes Audit Q10 runtime hipFree/hipMalloc stall!
struct Qwen4VisScratch {
    static constexpr int kSdpaQTile = 512;

    void*    base          = nullptr;
    size_t   total_bytes   = 0;
    int      cap_patches   = 0;

    void*    d_h           = nullptr; // [N_p, 1152]
    void*    d_norm        = nullptr; // [N_p, 1152]
    void*    d_proj_out    = nullptr; // [N_p, 1152]
    int32_t* d_pos_idx     = nullptr; // [N_p, 4]
    float*   d_pos_w       = nullptr; // [N_p, 4]
    float*   d_cos         = nullptr; // [N_p, 72]
    float*   d_sin         = nullptr; // [N_p, 72]

    void*    d_patches      = nullptr; // [N_p, 1536]
    void*    d_qkv          = nullptr; // [N_p, 3456]
    float*   d_sdpa_scores  = nullptr; // [kSdpaQTile, cap_patches] FP32 (aliases d_qkv)
    void*    d_sdpa_probs   = nullptr; // [kSdpaQTile, cap_patches] BF16 (aliases d_qkv)
    void*    d_q            = nullptr; // [16, N_p, 72]
    void*    d_k            = nullptr; // [16, N_p, 72]
    void*    d_v            = nullptr; // [16, N_p, 72]
    void*    d_attn_out     = nullptr; // [N_p, 1152]
    void*    d_mlp_inter    = nullptr; // [N_p, 4304]
    void*    d_merger_inter = nullptr; // [N_m, 4608]
    void*    d_merger_out   = nullptr; // [N_m, 2048]

    // Pinned host staging buffers (0 pageable bounce-buffer lock!)
    uint16_t* h_patches_pinned = nullptr;
    int32_t*  h_pos_idx_pinned = nullptr;
    float*    h_pos_w_pinned   = nullptr;
    float*    h_cos_pinned     = nullptr;
    float*    h_sin_pinned     = nullptr;
    uint16_t* h_out_pinned     = nullptr;

    void release() {
        if (base)             { (void)hipFree(base);                 base = nullptr; }
        if (h_patches_pinned) { (void)hipHostFree(h_patches_pinned); h_patches_pinned = nullptr; }
        if (h_pos_idx_pinned) { (void)hipHostFree(h_pos_idx_pinned); h_pos_idx_pinned = nullptr; }
        if (h_pos_w_pinned)   { (void)hipHostFree(h_pos_w_pinned);   h_pos_w_pinned = nullptr; }
        if (h_cos_pinned)     { (void)hipHostFree(h_cos_pinned);     h_cos_pinned = nullptr; }
        if (h_sin_pinned)     { (void)hipHostFree(h_sin_pinned);     h_sin_pinned = nullptr; }
        if (h_out_pinned)     { (void)hipHostFree(h_out_pinned);     h_out_pinned = nullptr; }
        *this = Qwen4VisScratch{};
    }

    bool allocate_once(int max_patches) {
        release();
        const int cap = std::max(max_patches, 256);
        const size_t Np = static_cast<size_t>(cap);
        const size_t Nm = (Np + 3) / 4;

        auto layout = [&](uint8_t* ptr) -> size_t {
            size_t off = 0;
            auto take = [&](size_t bytes) -> void* {
                off = align_up(off, 256);
                void* p = ptr ? (ptr + off) : nullptr;
                off += bytes;
                return p;
            };
            d_h        = take(Np * kQwen4VisHiddenSize * 2);
            d_norm     = take(Np * kQwen4VisHiddenSize * 2);
            d_proj_out = take(Np * kQwen4VisHiddenSize * 2);
            d_pos_idx  = static_cast<int32_t*>(take(Np * 4 * sizeof(int32_t)));
            d_pos_w    = static_cast<float*>(take(Np * 4 * sizeof(float)));
            d_cos      = static_cast<float*>(take(Np * kQwen4VisHeadDim * sizeof(float)));
            d_sin      = static_cast<float*>(take(Np * kQwen4VisHeadDim * sizeof(float)));

            off = align_up(off, 256);
            const size_t ws_base = off;

            size_t off_a = ws_base;
            d_patches = ptr ? (ptr + off_a) : nullptr;
            off_a += Np * kQwen4VisPatchDim * 2;

            size_t off_b = ws_base;
            auto take_b = [&](size_t bytes) -> void* {
                off_b = align_up(off_b, 256);
                void* p = ptr ? (ptr + off_b) : nullptr;
                off_b += bytes;
                return p;
            };
            const size_t qkv_bytes    = Np * (3 * kQwen4VisHiddenSize) * 2;
            const size_t sdpa_s_bytes = align_up(static_cast<size_t>(kSdpaQTile) * Np * sizeof(float), 256);
            const size_t sdpa_p_bytes = align_up(static_cast<size_t>(kSdpaQTile) * Np * sizeof(uint16_t), 256);
            uint8_t* b0 = static_cast<uint8_t*>(take_b(std::max(qkv_bytes, sdpa_s_bytes + sdpa_p_bytes)));
            d_qkv         = b0;
            d_sdpa_scores = reinterpret_cast<float*>(b0);
            d_sdpa_probs  = b0 ? (b0 + sdpa_s_bytes) : nullptr;
            d_q           = take_b(Np * kQwen4VisHiddenSize * 2);
            d_k           = take_b(Np * kQwen4VisHiddenSize * 2);
            d_v           = take_b(Np * kQwen4VisHiddenSize * 2);
            d_attn_out    = take_b(Np * kQwen4VisHiddenSize * 2);

            size_t off_c = ws_base;
            d_mlp_inter = ptr ? (ptr + off_c) : nullptr;
            off_c += Np * kQwen4VisIntermediateSize * 2;

            size_t off_d = ws_base;
            d_merger_inter = ptr ? (ptr + off_d) : nullptr;
            off_d = align_up(off_d + Nm * kQwen4VisMergerInDim * 2, 256);
            d_merger_out = ptr ? (ptr + off_d) : nullptr;
            off_d += Nm * kQwen4VisOutHiddenSize * 2;

            return align_up(std::max({off_a, off_b, off_c, off_d}), 256);
        };

        const size_t bytes = layout(nullptr);
        void* raw = nullptr;
        if (hipMalloc(&raw, bytes) != hipSuccess || !raw) {
            std::fprintf(stderr, "[sybila_qwen4_vit] ERROR: hipMalloc(scratch %.1f MiB) failed\n",
                         static_cast<double>(bytes) / (1024.0 * 1024.0));
            return false;
        }
        base        = raw;
        total_bytes = bytes;
        cap_patches = cap;
        (void)layout(static_cast<uint8_t*>(raw));

        if (hipHostMalloc(reinterpret_cast<void**>(&h_patches_pinned),
                          Np * kQwen4VisPatchDim * sizeof(uint16_t), hipHostMallocDefault) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&h_pos_idx_pinned),
                          Np * 4 * sizeof(int32_t), hipHostMallocDefault) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&h_pos_w_pinned),
                          Np * 4 * sizeof(float), hipHostMallocDefault) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&h_cos_pinned),
                          Np * kQwen4VisHeadDim * sizeof(float), hipHostMallocDefault) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&h_sin_pinned),
                          Np * kQwen4VisHeadDim * sizeof(float), hipHostMallocDefault) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&h_out_pinned),
                          Nm * kQwen4VisOutHiddenSize * sizeof(uint16_t), hipHostMallocDefault) != hipSuccess) {
            std::fprintf(stderr, "[sybila_qwen4_vit] ERROR: hipHostMalloc pinned staging failed\n");
            release();
            return false;
        }
        return true;
    }
};

struct Qwen4PreppedImage {
    VisionImageGrid       grid;
    std::vector<uint16_t> patches_bf16;
    std::vector<int32_t>  pos_idx;
    std::vector<float>    pos_w;
    std::vector<float>    cos_f32;
    std::vector<float>    sin_f32;
};

void preprocess_qwen4_rgb_to_patches(
    const uint8_t* src_rgb, int src_w, int src_h,
    const VisionImageGrid& grid,
    const double inv_freq[kQwen4VisHeadDim / 4],
    Qwen4PreppedImage& out)
{
    constexpr int kNumFreq = kQwen4VisHeadDim / 4; // 18
    const int h_bar = grid.grid_h * kQwen4VisPatchSize;
    const int w_bar = grid.grid_w * kQwen4VisPatchSize;
    const size_t np = static_cast<size_t>(grid.patch_tokens());

    std::vector<float> resized_rgb;
    resize_rgb_bicubic_pil(src_rgb, src_w, src_h, resized_rgb, w_bar, h_bar);

    out.grid = grid;
    out.patches_bf16.resize(np * kQwen4VisPatchDim);
    out.pos_idx.resize(np * 4);
    out.pos_w.resize(np * 4);
    out.cos_f32.resize(np * kQwen4VisHeadDim);
    out.sin_f32.resize(np * kQwen4VisHeadDim);

    std::vector<int>   h0_arr(static_cast<size_t>(grid.grid_h)), h1_arr(static_cast<size_t>(grid.grid_h));
    std::vector<float> dh_arr(static_cast<size_t>(grid.grid_h));
    for (int ph = 0; ph < grid.grid_h; ++ph) {
        const double h_idx = (grid.grid_h > 1)
            ? (static_cast<double>(ph) * static_cast<double>(kQwen4VisGridPerSide - 1) / static_cast<double>(grid.grid_h - 1))
            : 0.0;
        const int h0 = std::clamp(static_cast<int>(std::floor(h_idx)), 0, kQwen4VisGridPerSide - 1);
        h0_arr[static_cast<size_t>(ph)] = h0;
        h1_arr[static_cast<size_t>(ph)] = std::min(h0 + 1, kQwen4VisGridPerSide - 1);
        dh_arr[static_cast<size_t>(ph)] = static_cast<float>(h_idx - static_cast<double>(h0));
    }
    std::vector<int>   w0_arr(static_cast<size_t>(grid.grid_w)), w1_arr(static_cast<size_t>(grid.grid_w));
    std::vector<float> dw_arr(static_cast<size_t>(grid.grid_w));
    for (int pw = 0; pw < grid.grid_w; ++pw) {
        const double w_idx = (grid.grid_w > 1)
            ? (static_cast<double>(pw) * static_cast<double>(kQwen4VisGridPerSide - 1) / static_cast<double>(grid.grid_w - 1))
            : 0.0;
        const int w0 = std::clamp(static_cast<int>(std::floor(w_idx)), 0, kQwen4VisGridPerSide - 1);
        w0_arr[static_cast<size_t>(pw)] = w0;
        w1_arr[static_cast<size_t>(pw)] = std::min(w0 + 1, kQwen4VisGridPerSide - 1);
        dw_arr[static_cast<size_t>(pw)] = static_cast<float>(w_idx - static_cast<double>(w0));
    }

    std::vector<float> h_cos_tab(static_cast<size_t>(grid.grid_h) * kNumFreq);
    std::vector<float> h_sin_tab(static_cast<size_t>(grid.grid_h) * kNumFreq);
    for (int ph = 0; ph < grid.grid_h; ++ph) {
        for (int f = 0; f < kNumFreq; ++f) {
            const double ang = static_cast<double>(ph) * inv_freq[f];
            h_cos_tab[static_cast<size_t>(ph) * kNumFreq + f] = static_cast<float>(std::cos(ang));
            h_sin_tab[static_cast<size_t>(ph) * kNumFreq + f] = static_cast<float>(std::sin(ang));
        }
    }
    std::vector<float> w_cos_tab(static_cast<size_t>(grid.grid_w) * kNumFreq);
    std::vector<float> w_sin_tab(static_cast<size_t>(grid.grid_w) * kNumFreq);
    for (int pw = 0; pw < grid.grid_w; ++pw) {
        for (int f = 0; f < kNumFreq; ++f) {
            const double ang = static_cast<double>(pw) * inv_freq[f];
            w_cos_tab[static_cast<size_t>(pw) * kNumFreq + f] = static_cast<float>(std::cos(ang));
            w_sin_tab[static_cast<size_t>(pw) * kNumFreq + f] = static_cast<float>(std::sin(ang));
        }
    }

    // Spatial-merge-grouped patch order: (bh, bw, mh, mw)
    const int blocks_h = grid.merged_h;
    const int blocks_w = grid.merged_w;
    size_t p_idx = 0;
    for (int bh = 0; bh < blocks_h; ++bh) {
        for (int bw = 0; bw < blocks_w; ++bw) {
            for (int mh = 0; mh < kQwen4VisSpatialMergeSize; ++mh) {
                for (int mw = 0; mw < kQwen4VisSpatialMergeSize; ++mw) {
                    const int ph = bh * kQwen4VisSpatialMergeSize + mh;
                    const int pw = bw * kQwen4VisSpatialMergeSize + mw;
                    uint16_t* dst_patch = out.patches_bf16.data() + p_idx * kQwen4VisPatchDim;
                    const int y_base = ph * kQwen4VisPatchSize;
                    const int x_base = pw * kQwen4VisPatchSize;

                    for (int py = 0; py < kQwen4VisPatchSize; ++py) {
                        const float* img_row = resized_rgb.data() +
                            (static_cast<size_t>(y_base + py) * static_cast<size_t>(w_bar) +
                             static_cast<size_t>(x_base)) * 3;
                        for (int px = 0; px < kQwen4VisPatchSize; ++px) {
                            const int sp = py * kQwen4VisPatchSize + px;
                            const uint16_t rb = f32_to_bf16_rne_cpu((img_row[px * 3 + 0] / 255.0f - 0.5f) * 2.0f);
                            const uint16_t gb = f32_to_bf16_rne_cpu((img_row[px * 3 + 1] / 255.0f - 0.5f) * 2.0f);
                            const uint16_t bb = f32_to_bf16_rne_cpu((img_row[px * 3 + 2] / 255.0f - 0.5f) * 2.0f);
                            dst_patch[0 * 256 + sp] = rb;
                            dst_patch[1 * 256 + sp] = rb;
                            dst_patch[2 * 256 + sp] = gb;
                            dst_patch[3 * 256 + sp] = gb;
                            dst_patch[4 * 256 + sp] = bb;
                            dst_patch[5 * 256 + sp] = bb;
                        }
                    }

                    const int h0 = h0_arr[static_cast<size_t>(ph)], h1 = h1_arr[static_cast<size_t>(ph)];
                    const float dh = dh_arr[static_cast<size_t>(ph)];
                    const int w0 = w0_arr[static_cast<size_t>(pw)], w1 = w1_arr[static_cast<size_t>(pw)];
                    const float dw = dw_arr[static_cast<size_t>(pw)];
                    int32_t* pidx = out.pos_idx.data() + p_idx * 4;
                    float*   pwgt = out.pos_w.data() + p_idx * 4;
                    pidx[0] = h0 * kQwen4VisGridPerSide + w0;
                    pidx[1] = h0 * kQwen4VisGridPerSide + w1;
                    pidx[2] = h1 * kQwen4VisGridPerSide + w0;
                    pidx[3] = h1 * kQwen4VisGridPerSide + w1;
                    pwgt[0] = (1.0f - dh) * (1.0f - dw);
                    pwgt[1] = (1.0f - dh) * dw;
                    pwgt[2] = dh * (1.0f - dw);
                    pwgt[3] = dh * dw;

                    float* crow = out.cos_f32.data() + p_idx * kQwen4VisHeadDim;
                    float* srow = out.sin_f32.data() + p_idx * kQwen4VisHeadDim;
                    const float* hc = h_cos_tab.data() + static_cast<size_t>(ph) * kNumFreq;
                    const float* hs = h_sin_tab.data() + static_cast<size_t>(ph) * kNumFreq;
                    const float* wc = w_cos_tab.data() + static_cast<size_t>(pw) * kNumFreq;
                    const float* ws = w_sin_tab.data() + static_cast<size_t>(pw) * kNumFreq;
                    std::memcpy(crow + 0,            hc, kNumFreq * sizeof(float));
                    std::memcpy(crow + kNumFreq,     wc, kNumFreq * sizeof(float));
                    std::memcpy(crow + 2 * kNumFreq, hc, kNumFreq * sizeof(float));
                    std::memcpy(crow + 3 * kNumFreq, wc, kNumFreq * sizeof(float));
                    std::memcpy(srow + 0,            hs, kNumFreq * sizeof(float));
                    std::memcpy(srow + kNumFreq,     ws, kNumFreq * sizeof(float));
                    std::memcpy(srow + 2 * kNumFreq, hs, kNumFreq * sizeof(float));
                    std::memcpy(srow + 3 * kNumFreq, ws, kNumFreq * sizeof(float));

                    ++p_idx;
                }
            }
        }
    }
}

class Qwen4VisionBackend final : public IVisionBackend {
public:
    Qwen4VisionBackend() {
        constexpr int kSpatialDim = kQwen4VisHeadDim / 2; // 36
        constexpr int kNumFreq    = kSpatialDim / 2;      // 18
        for (int i = 0; i < kNumFreq; ++i) {
            inv_freq_[i] = 1.0 / std::pow(
                kQwen4VisRopeTheta, (2.0 * static_cast<double>(i)) / static_cast<double>(kSpatialDim));
        }
    }

    ~Qwen4VisionBackend() override { shutdown(); }

    ModelFamily family() const override { return ModelFamily::kQwen4; }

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
        device_id_ = device_id;
        constexpr int kMinArea = (kQwen4VisPatchSize * kQwen4VisSpatialMergeSize) *
                                 (kQwen4VisPatchSize * kQwen4VisSpatialMergeSize); // 1024
        max_image_pixels_ = std::max(max_size_param > 0 ? max_size_param : kQwen4VisDefaultMaxPixels, kMinArea);

        HipDeviceGuard guard(device_id_);
        if (!guard.ok) {
            std::fprintf(stderr, "[sybila_qwen4_vit] ERROR: hipSetDevice(%d) failed\n", device_id_);
            return false;
        }
        if (hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking) != hipSuccess) {
            std::fprintf(stderr, "[sybila_qwen4_vit] ERROR: hipStreamCreateWithFlags failed\n");
            return false;
        }
        if (!rocblas_.init(stream_)) {
            std::fprintf(stderr, "[sybila_qwen4_vit] ERROR: VisionRocBlas::init failed\n");
            cleanup_locked();
            return false;
        }

        // 1. Register all 333 model.visual.* tensors
        struct Spec { std::string name; void** dst_ptr; size_t elems; size_t byte_off; };
        std::vector<Spec> specs;
        specs.reserve(333);
        auto add = [&](std::string name, void** ptr, size_t elems) {
            specs.push_back(Spec{std::move(name), ptr, elems, 0});
        };
        add("model.visual.patch_embed.proj.weight", &w_.patch_proj_w, static_cast<size_t>(kQwen4VisHiddenSize) * kQwen4VisPatchDim);
        add("model.visual.patch_embed.proj.bias",   &w_.patch_proj_b, static_cast<size_t>(kQwen4VisHiddenSize));
        add("model.visual.pos_embed.weight",        &w_.pos_embed_w,  static_cast<size_t>(kQwen4VisNumPosEmbeds) * kQwen4VisHiddenSize);
        for (int l = 0; l < kQwen4VisDepth; ++l) {
            const std::string p = "model.visual.blocks." + std::to_string(l) + ".";
            auto& b = w_.blocks[l];
            add(p + "norm1.weight",         &b.norm1_w, static_cast<size_t>(kQwen4VisHiddenSize));
            add(p + "norm1.bias",           &b.norm1_b, static_cast<size_t>(kQwen4VisHiddenSize));
            add(p + "attn.qkv.weight",      &b.qkv_w,   static_cast<size_t>(3 * kQwen4VisHiddenSize) * kQwen4VisHiddenSize);
            add(p + "attn.qkv.bias",        &b.qkv_b,   static_cast<size_t>(3 * kQwen4VisHiddenSize));
            add(p + "attn.proj.weight",     &b.proj_w,  static_cast<size_t>(kQwen4VisHiddenSize) * kQwen4VisHiddenSize);
            add(p + "attn.proj.bias",       &b.proj_b,  static_cast<size_t>(kQwen4VisHiddenSize));
            add(p + "norm2.weight",         &b.norm2_w, static_cast<size_t>(kQwen4VisHiddenSize));
            add(p + "norm2.bias",           &b.norm2_b, static_cast<size_t>(kQwen4VisHiddenSize));
            add(p + "mlp.linear_fc1.weight",&b.fc1_w,   static_cast<size_t>(kQwen4VisIntermediateSize) * kQwen4VisHiddenSize);
            add(p + "mlp.linear_fc1.bias",  &b.fc1_b,   static_cast<size_t>(kQwen4VisIntermediateSize));
            add(p + "mlp.linear_fc2.weight",&b.fc2_w,   static_cast<size_t>(kQwen4VisHiddenSize) * kQwen4VisIntermediateSize);
            add(p + "mlp.linear_fc2.bias",  &b.fc2_b,   static_cast<size_t>(kQwen4VisHiddenSize));
        }
        add("model.visual.merger.norm.weight",       &w_.merger_norm_w, static_cast<size_t>(kQwen4VisHiddenSize));
        add("model.visual.merger.norm.bias",         &w_.merger_norm_b, static_cast<size_t>(kQwen4VisHiddenSize));
        add("model.visual.merger.linear_fc1.weight", &w_.merger_fc1_w,  static_cast<size_t>(kQwen4VisMergerInDim) * kQwen4VisMergerInDim);
        add("model.visual.merger.linear_fc1.bias",   &w_.merger_fc1_b,  static_cast<size_t>(kQwen4VisMergerInDim));
        add("model.visual.merger.linear_fc2.weight", &w_.merger_fc2_w,  static_cast<size_t>(kQwen4VisOutHiddenSize) * kQwen4VisMergerInDim);
        add("model.visual.merger.linear_fc2.bias",   &w_.merger_fc2_b,  static_cast<size_t>(kQwen4VisOutHiddenSize));

        SafetensorsIndex st;
        std::string st_err;
        if (!st.open(manifest.model_dir, &st_err)) {
            std::fprintf(stderr, "[sybila_qwen4_vit] ERROR: SafetensorsIndex::open failed: %s\n", st_err.c_str());
            cleanup_locked();
            return false;
        }

        size_t total_w_bytes = 0;
        std::vector<const SafetensorEntry*> entries(specs.size(), nullptr);
        for (size_t i = 0; i < specs.size(); ++i) {
            const SafetensorEntry* e = st.find(specs[i].name);
            if (!e) {
                std::fprintf(stderr, "[sybila_qwen4_vit] ERROR: missing tensor %s\n", specs[i].name.c_str());
                cleanup_locked();
                return false;
            }
            const size_t eb = dtype_elem_bytes(e->dtype);
            if ((e->dtype != DType::kBF16 && e->dtype != DType::kFP32 && e->dtype != DType::kFP16) ||
                e->byte_size != specs[i].elems * eb) {
                std::fprintf(stderr, "[sybila_qwen4_vit] ERROR: shape/dtype mismatch for %s\n", specs[i].name.c_str());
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
            std::fprintf(stderr, "[sybila_qwen4_vit] ERROR: hipMalloc(weights %.1f MiB) failed\n",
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
            std::fprintf(stderr, "[sybila_qwen4_vit] ERROR: hipHostMalloc(%.1f MiB) failed\n",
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
            std::fprintf(stderr, "[sybila_qwen4_vit] ERROR: weight load failed: %s\n", st_err.c_str());
            cleanup_locked();
            return false;
        }

        // 2. PRE-ALLOCATE VisionScratch ONCE for max_image_pixels_ (Audit Fix Q10!)
        // Smart-resize guarantees h_bar * w_bar <= max_image_pixels_ (plus small rounding headroom)
        const int max_patches = std::max(
            256,
            ((max_image_pixels_ + kQwen4VisPatchSize * kQwen4VisPatchSize - 1) /
             (kQwen4VisPatchSize * kQwen4VisPatchSize)) + 256);
        if (!scratch_.allocate_once(max_patches)) {
            cleanup_locked();
            return false;
        }

        loaded_ = true;
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
            "[sybila_qwen4_vit] Loaded %zu tensors (%.1f MiB weights + %.1f MiB pre-alloc scratch) on GPU %d in %.1f ms (max_pixels=%d)\n",
            specs.size(),
            static_cast<double>(w_.total_bytes) / (1024.0 * 1024.0),
            static_cast<double>(scratch_.total_bytes) / (1024.0 * 1024.0),
            device_id_, ms, max_image_pixels_);
        return true;
    }

    VisionEncodeOutput encode_images(
        const std::vector<std::vector<uint8_t>>& raw_images,
        VisionEmbeddingCache& cache) override
    {
        VisionEncodeOutput out;
        if (raw_images.empty()) { out.ok = true; return out; }

        int max_px = kQwen4VisDefaultMaxPixels;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!loaded_) { out.error = "Qwen4 vision encoder not loaded"; return out; }
            max_px = max_image_pixels_;
        }

        struct WorkItem {
            Digest256       digest = kZeroDigest256;
            VisionCacheKey  ckey;
            VisionImageGrid grid;
            std::shared_ptr<const VisionCacheValue> hit;
            Qwen4PreppedImage prepped;
        };
        std::vector<WorkItem> work(raw_images.size());

        // Phase 1 (LOCK-FREE CPU): 256-bit hash + 64-slot shared LRU lookup
        bool any_miss = false;
        for (size_t i = 0; i < raw_images.size(); ++i) {
            if (raw_images[i].empty()) {
                out.error = "Empty raw image buffer at index " + std::to_string(i);
                return out;
            }
            work[i].digest = compute_digest_256(raw_images[i].data(), raw_images[i].size(), 0x5157454E34ULL);
            work[i].ckey   = VisionCacheKey{work[i].digest, ModelFamily::kQwen4, max_px};
            work[i].hit    = cache.get(work[i].ckey);
            if (work[i].hit) {
                work[i].grid = work[i].hit->grid;
                out.cache_hits += 1;
            } else {
                any_miss = true;
            }
        }

        // Phase 2 (LOCK-FREE CPU outside GPU mutex): decode + smart resize + PIL bicubic + pack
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
                if (!compute_qwen4_smart_resize(h, w, kQwen4VisMinPixels, max_px, work[i].grid, &derr)) {
                    out.error = "Image #" + std::to_string(i) + ": " + derr;
                    return out;
                }
                preprocess_qwen4_rgb_to_patches(rgb.data(), w, h, work[i].grid, inv_freq_, work[i].prepped);
            }
        }

        // Phase 3 (UNDER GPU LOCK): Strictly 1-image-at-a-time deterministic forward
        if (any_miss) {
            std::lock_guard<std::mutex> lk(mu_);
            if (!loaded_) { out.error = "Qwen4 vision encoder unloaded concurrently"; return out; }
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
                std::vector<uint16_t> embeds;
                if (!run_single_image_gpu_locked(work[i].prepped, embeds, out.error)) {
                    return out;
                }
                cache.put(work[i].ckey, work[i].grid, std::move(embeds));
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
    int             max_image_pixels_ = kQwen4VisDefaultMaxPixels;
    double          inv_freq_[kQwen4VisHeadDim / 4] = {};
    hipStream_t     stream_           = nullptr;
    VisionRocBlas   rocblas_;
    Qwen4VisWeights w_;
    Qwen4VisScratch scratch_;

    void cleanup_locked() {
        HipDeviceGuard guard(device_id_);
        if (stream_) (void)hipStreamSynchronize(stream_);
        rocblas_.destroy();
        scratch_.release();
        if (w_.base) { (void)hipFree(w_.base); w_.base = nullptr; }
        w_ = Qwen4VisWeights{};
        if (stream_) { (void)hipStreamDestroy(stream_); stream_ = nullptr; }
        loaded_ = false;
    }

    bool run_single_image_gpu_locked(
        const Qwen4PreppedImage& img,
        std::vector<uint16_t>& out_embeds_bf16,
        std::string& err)
    {
        const int n_patches = img.grid.patch_tokens();
        const int n_merged  = img.grid.merged_tokens();
        if (n_patches <= 0 || n_merged <= 0 || n_patches > scratch_.cap_patches) {
            err = "Qwen4 image patch count exceeds pre-allocated VisionScratch";
            return false;
        }

        std::memcpy(scratch_.h_patches_pinned, img.patches_bf16.data(), img.patches_bf16.size() * sizeof(uint16_t));
        std::memcpy(scratch_.h_pos_idx_pinned, img.pos_idx.data(),      img.pos_idx.size() * sizeof(int32_t));
        std::memcpy(scratch_.h_pos_w_pinned,   img.pos_w.data(),        img.pos_w.size() * sizeof(float));
        std::memcpy(scratch_.h_cos_pinned,     img.cos_f32.data(),      img.cos_f32.size() * sizeof(float));
        std::memcpy(scratch_.h_sin_pinned,     img.sin_f32.data(),      img.sin_f32.size() * sizeof(float));

        hipStream_t s = stream_;
        if (hipMemcpyAsync(scratch_.d_patches, scratch_.h_patches_pinned,
                           img.patches_bf16.size() * sizeof(uint16_t), hipMemcpyHostToDevice, s) != hipSuccess ||
            hipMemcpyAsync(scratch_.d_pos_idx, scratch_.h_pos_idx_pinned,
                           img.pos_idx.size() * sizeof(int32_t), hipMemcpyHostToDevice, s) != hipSuccess ||
            hipMemcpyAsync(scratch_.d_pos_w, scratch_.h_pos_w_pinned,
                           img.pos_w.size() * sizeof(float), hipMemcpyHostToDevice, s) != hipSuccess ||
            hipMemcpyAsync(scratch_.d_cos, scratch_.h_cos_pinned,
                           img.cos_f32.size() * sizeof(float), hipMemcpyHostToDevice, s) != hipSuccess ||
            hipMemcpyAsync(scratch_.d_sin, scratch_.h_sin_pinned,
                           img.sin_f32.size() * sizeof(float), hipMemcpyHostToDevice, s) != hipSuccess) {
            err = "H2D copy failed in Qwen4VisionBackend";
            (void)hipStreamSynchronize(s);
            return false;
        }

        // PatchEmbed + bias + bilinear 4-corner pos_embed
        if (!rocblas_.gemm_bf16_nt(scratch_.d_patches, w_.patch_proj_w, scratch_.d_h,
                                   n_patches, kQwen4VisHiddenSize, kQwen4VisPatchDim)) {
            err = "Qwen4 patch_proj GEMM failed";
            (void)hipStreamSynchronize(s);
            return false;
        }
        sybila_vision_patch_bias_pos_embed_bf16(
            scratch_.d_h, w_.patch_proj_b, w_.pos_embed_w,
            scratch_.d_pos_idx, scratch_.d_pos_w, scratch_.d_h,
            n_patches, kQwen4VisHiddenSize, s);

        // 27 Qwen4 ViT Blocks
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kQwen4VisHeadDim));
        for (int l = 0; l < kQwen4VisDepth; ++l) {
            const auto& blk = w_.blocks[l];

            sybila_vision_layernorm_bf16(
                scratch_.d_h, blk.norm1_w, blk.norm1_b, scratch_.d_norm,
                n_patches, kQwen4VisHiddenSize, kQwen4VisLayerNormEps, s);

            if (!rocblas_.gemm_bf16_nt(scratch_.d_norm, blk.qkv_w, scratch_.d_qkv,
                                       n_patches, 3 * kQwen4VisHiddenSize, kQwen4VisHiddenSize)) {
                err = "Qwen4 qkv GEMM failed";
                (void)hipStreamSynchronize(s);
                return false;
            }
            sybila_vision_qkv_rope_split_bf16(
                scratch_.d_qkv, blk.qkv_b, scratch_.d_cos, scratch_.d_sin,
                scratch_.d_q, scratch_.d_k, scratch_.d_v,
                n_patches, kQwen4VisNumHeads, kQwen4VisHeadDim, /*rope_mode=*/1, s);

            if (n_patches <= 1024) {
                sybila_vision_sdpa_varlen_bf16(
                    scratch_.d_q, scratch_.d_k, scratch_.d_v, scratch_.d_attn_out,
                    nullptr, 1, n_patches, kQwen4VisNumHeads, kQwen4VisHeadDim, attn_scale, s);
            } else {
                const auto* q_base = static_cast<const uint16_t*>(scratch_.d_q);
                const auto* k_base = static_cast<const uint16_t*>(scratch_.d_k);
                const auto* v_base = static_cast<const uint16_t*>(scratch_.d_v);
                auto*       o_base = static_cast<uint16_t*>(scratch_.d_attn_out);
                const size_t head_elems = static_cast<size_t>(n_patches) * kQwen4VisHeadDim;
                for (int h = 0; h < kQwen4VisNumHeads; ++h) {
                    const uint16_t* Qh = q_base + static_cast<size_t>(h) * head_elems;
                    const uint16_t* Kh = k_base + static_cast<size_t>(h) * head_elems;
                    const uint16_t* Vh = v_base + static_cast<size_t>(h) * head_elems;
                    for (int q0 = 0; q0 < n_patches; q0 += Qwen4VisScratch::kSdpaQTile) {
                        const int bq = std::min(Qwen4VisScratch::kSdpaQTile, n_patches - q0);
                        if (!rocblas_.gemm_bf16_nt(
                                Qh + static_cast<size_t>(q0) * kQwen4VisHeadDim,
                                Kh, scratch_.d_sdpa_scores, bq, n_patches, kQwen4VisHeadDim, true)) {
                            err = "Qwen4 SDPA QK^T GEMM failed";
                            (void)hipStreamSynchronize(s);
                            return false;
                        }
                        sybila_vision_softmax_scale_f32_to_bf16(
                            scratch_.d_sdpa_scores, scratch_.d_sdpa_probs, bq, n_patches, attn_scale, s);
                        if (!rocblas_.gemm_bf16_nn_strided_c(
                                scratch_.d_sdpa_probs, Vh,
                                o_base + static_cast<size_t>(q0) * kQwen4VisHiddenSize + h * kQwen4VisHeadDim,
                                bq, kQwen4VisHeadDim, n_patches, kQwen4VisHiddenSize)) {
                            err = "Qwen4 SDPA PV GEMM failed";
                            (void)hipStreamSynchronize(s);
                            return false;
                        }
                    }
                }
            }

            if (!rocblas_.gemm_bf16_nt(scratch_.d_attn_out, blk.proj_w, scratch_.d_proj_out,
                                       n_patches, kQwen4VisHiddenSize, kQwen4VisHiddenSize)) {
                err = "Qwen4 attn proj GEMM failed";
                (void)hipStreamSynchronize(s);
                return false;
            }
            sybila_vision_bias_residual_bf16(
                scratch_.d_proj_out, blk.proj_b, scratch_.d_h, scratch_.d_h,
                n_patches, kQwen4VisHiddenSize, s);

            // MLP: norm2 -> fc1 -> gelu_tanh -> fc2 + residual
            sybila_vision_layernorm_bf16(
                scratch_.d_h, blk.norm2_w, blk.norm2_b, scratch_.d_norm,
                n_patches, kQwen4VisHiddenSize, kQwen4VisLayerNormEps, s);
            if (!rocblas_.gemm_bf16_nt(scratch_.d_norm, blk.fc1_w, scratch_.d_mlp_inter,
                                       n_patches, kQwen4VisIntermediateSize, kQwen4VisHiddenSize)) {
                err = "Qwen4 mlp fc1 GEMM failed";
                (void)hipStreamSynchronize(s);
                return false;
            }
            sybila_vision_bias_gelu_bf16(
                scratch_.d_mlp_inter, blk.fc1_b, scratch_.d_mlp_inter,
                n_patches, kQwen4VisIntermediateSize, /*gelu_mode=*/0, s);
            if (!rocblas_.gemm_bf16_nt(scratch_.d_mlp_inter, blk.fc2_w, scratch_.d_proj_out,
                                       n_patches, kQwen4VisHiddenSize, kQwen4VisIntermediateSize)) {
                err = "Qwen4 mlp fc2 GEMM failed";
                (void)hipStreamSynchronize(s);
                return false;
            }
            sybila_vision_bias_residual_bf16(
                scratch_.d_proj_out, blk.fc2_b, scratch_.d_h, scratch_.d_h,
                n_patches, kQwen4VisHiddenSize, s);
        }

        // PatchMerger (pre-shuffle LayerNorm -> [N_m, 4608] -> fc1 + exact erf GELU -> fc2 + bias)
        sybila_vision_layernorm_bf16(
            scratch_.d_h, w_.merger_norm_w, w_.merger_norm_b, scratch_.d_norm,
            n_patches, kQwen4VisHiddenSize, kQwen4VisLayerNormEps, s);
        if (!rocblas_.gemm_bf16_nt(scratch_.d_norm, w_.merger_fc1_w, scratch_.d_merger_inter,
                                   n_merged, kQwen4VisMergerInDim, kQwen4VisMergerInDim)) {
            err = "Qwen4 merger fc1 GEMM failed";
            (void)hipStreamSynchronize(s);
            return false;
        }
        sybila_vision_bias_gelu_bf16(
            scratch_.d_merger_inter, w_.merger_fc1_b, scratch_.d_merger_inter,
            n_merged, kQwen4VisMergerInDim, /*gelu_mode=*/1, s);
        if (!rocblas_.gemm_bf16_nt(scratch_.d_merger_inter, w_.merger_fc2_w, scratch_.d_merger_out,
                                   n_merged, kQwen4VisOutHiddenSize, kQwen4VisMergerInDim)) {
            err = "Qwen4 merger fc2 GEMM failed";
            (void)hipStreamSynchronize(s);
            return false;
        }
        sybila_vision_bias_residual_bf16(
            scratch_.d_merger_out, w_.merger_fc2_b, nullptr, scratch_.d_merger_out,
            n_merged, kQwen4VisOutHiddenSize, s);

        const size_t out_elems = static_cast<size_t>(n_merged) * kQwen4VisOutHiddenSize;
        if (hipMemcpyAsync(scratch_.h_out_pinned, scratch_.d_merger_out,
                           out_elems * sizeof(uint16_t), hipMemcpyDeviceToHost, s) != hipSuccess) {
            err = "D2H copy failed in Qwen4VisionBackend";
            (void)hipStreamSynchronize(s);
            return false;
        }
        hipError_t sync_err = hipStreamSynchronize(s);
        if (sync_err != hipSuccess) {
            err = std::string("Qwen4 vision HIP sync error: ") + hipGetErrorString(sync_err);
            return false;
        }
        out_embeds_bf16.resize(out_elems);
        std::memcpy(out_embeds_bf16.data(), scratch_.h_out_pinned, out_elems * sizeof(uint16_t));
        return true;
    }
};

} // namespace

std::unique_ptr<IVisionBackend> create_qwen4_vision_backend() {
    return std::make_unique<Qwen4VisionBackend>();
}

} // namespace sybila
