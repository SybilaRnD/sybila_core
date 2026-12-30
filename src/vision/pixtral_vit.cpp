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

struct PixtralBlockWeights {
    void* attn_norm_w = nullptr; // [2048]
    void* qkv_w       = nullptr; // [6144, 2048] stacked [wq; wk; wv]
    void* wo_w        = nullptr; // [2048, 2048]
    void* ffn_norm_w  = nullptr; // [2048]
    void* w13_w       = nullptr; // [12288, 2048] stacked [w1; w3]
    void* w2_w        = nullptr; // [2048, 6144]
};

struct PixtralWeights {
    void*  base            = nullptr;
    size_t total_bytes     = 0;
    void*  patch_conv_w    = nullptr; // [2048, 588]
    void*  ln_pre_w        = nullptr; // [2048]
    PixtralBlockWeights blocks[kPixtralDepth];
    void*  pre_proj_norm_w = nullptr; // [2048]
    void*  patch_merger_w  = nullptr; // [2048, 8192]
    void*  adapter_w_in    = nullptr; // [3072, 2048]
    void*  adapter_w_out   = nullptr; // [3072, 3072]
};

struct PixtralScratch {
    static constexpr int kSdpaQTile = 1024;

    void*  base        = nullptr;
    size_t total_bytes = 0;
    int    cap_patches = 0;

    void*  d_h           = nullptr; // [N_p, 2048] BF16
    void*  d_norm        = nullptr; // [N_p, 2048] BF16
    void*  d_proj_out    = nullptr; // [N_p, 2048] BF16
    float* d_cos         = nullptr; // [N_p, 64] FP32
    float* d_sin         = nullptr; // [N_p, 64] FP32

    void*  d_patches     = nullptr; // [N_p, 588] BF16
    void*  d_qkv         = nullptr; // [N_p, 6144] BF16
    float* d_sdpa_scores = nullptr; // [kSdpaQTile, cap_patches] FP32 (aliases d_qkv)
    void*  d_sdpa_probs  = nullptr; // [kSdpaQTile, cap_patches] BF16 (aliases d_qkv)
    void*  d_q           = nullptr; // [16, N_p, 128] BF16
    void*  d_k           = nullptr; // [16, N_p, 128] BF16
    void*  d_v           = nullptr; // [16, N_p, 128] BF16
    void*  d_attn_out    = nullptr; // [N_p, 2048] BF16
    void*  d_gate_up     = nullptr; // [N_p, 12288] BF16
    void*  d_swiglu      = nullptr; // [N_p, 6144] BF16
    void*  d_unfolded    = nullptr; // [N_m, 8192] BF16
    void*  d_merged      = nullptr; // [N_m, 2048] BF16
    void*  d_vla_inter   = nullptr; // [N_m, 3072] BF16
    void*  d_vla_out     = nullptr; // [N_m, 3072] BF16

    // Reusable pinned host staging buffers (0 pageable H2D/D2H!)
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
        *this = PixtralScratch{};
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

            d_h        = take(Np * kPixtralHiddenSize * 2);
            d_norm     = take(Np * kPixtralHiddenSize * 2);
            d_proj_out = take(Np * kPixtralHiddenSize * 2);
            d_cos      = static_cast<float*>(take(Np * (kPixtralHeadDim / 2) * sizeof(float)));
            d_sin      = static_cast<float*>(take(Np * (kPixtralHeadDim / 2) * sizeof(float)));

            off = align_up(off, 256);
            const size_t ws_base = off;

            // Stage A: patch_conv input
            size_t off_a = ws_base;
            d_patches = ptr ? (ptr + off_a) : nullptr;
            off_a += Np * kPixtralPatchDim * 2;

            // Stage B: attention (d_qkv dead once q/k/v split -> alias tiled SDPA scratch)
            size_t off_b = ws_base;
            auto take_b = [&](size_t bytes) -> void* {
                off_b = align_up(off_b, 256);
                void* p = ptr ? (ptr + off_b) : nullptr;
                off_b += bytes;
                return p;
            };
            const size_t qkv_bytes    = Np * (3 * kPixtralHiddenSize) * 2;
            const size_t sdpa_s_bytes = align_up(static_cast<size_t>(kSdpaQTile) * Np * sizeof(float), 256);
            const size_t sdpa_p_bytes = align_up(static_cast<size_t>(kSdpaQTile) * Np * sizeof(uint16_t), 256);
            uint8_t* b0 = static_cast<uint8_t*>(take_b(std::max(qkv_bytes, sdpa_s_bytes + sdpa_p_bytes)));
            d_qkv         = b0;
            d_sdpa_scores = reinterpret_cast<float*>(b0);
            d_sdpa_probs  = b0 ? (b0 + sdpa_s_bytes) : nullptr;
            d_q           = take_b(Np * kPixtralHiddenSize * 2);
            d_k           = take_b(Np * kPixtralHiddenSize * 2);
            d_v           = take_b(Np * kPixtralHiddenSize * 2);
            d_attn_out    = take_b(Np * kPixtralHiddenSize * 2);

            // Stage C: SwiGLU MLP
            size_t off_c = ws_base;
            auto take_c = [&](size_t bytes) -> void* {
                off_c = align_up(off_c, 256);
                void* p = ptr ? (ptr + off_c) : nullptr;
                off_c += bytes;
                return p;
            };
            d_gate_up = take_c(Np * (2 * kPixtralIntermediateSize) * 2);
            d_swiglu  = take_c(Np * kPixtralIntermediateSize * 2);

            // Stage D: PatchMerger + VisionLanguageAdapter
            size_t off_d = ws_base;
            auto take_d = [&](size_t bytes) -> void* {
                off_d = align_up(off_d, 256);
                void* p = ptr ? (ptr + off_d) : nullptr;
                off_d += bytes;
                return p;
            };
            d_unfolded  = take_d(Nm * kPixtralMergerInDim * 2);
            d_merged    = take_d(Nm * kPixtralHiddenSize * 2);
            d_vla_inter = take_d(Nm * kPixtralOutHiddenSize * 2);
            d_vla_out   = take_d(Nm * kPixtralOutHiddenSize * 2);

            return align_up(std::max({off_a, off_b, off_c, off_d}), 256);
        };

        const size_t bytes = layout(nullptr);
        void* raw = nullptr;
        if (hipMalloc(&raw, bytes) != hipSuccess || !raw) {
            std::fprintf(stderr, "[sybila_pixtral_vit] ERROR: hipMalloc(scratch %.1f MiB) failed\n",
                         static_cast<double>(bytes) / (1024.0 * 1024.0));
            return false;
        }
        base        = raw;
        total_bytes = bytes;
        cap_patches = cap;
        (void)layout(static_cast<uint8_t*>(raw));

        if (hipHostMalloc(reinterpret_cast<void**>(&h_patches_pinned),
                          Np * kPixtralPatchDim * sizeof(uint16_t), hipHostMallocDefault) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&h_cos_pinned),
                          Np * (kPixtralHeadDim / 2) * sizeof(float), hipHostMallocDefault) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&h_sin_pinned),
                          Np * (kPixtralHeadDim / 2) * sizeof(float), hipHostMallocDefault) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&h_out_pinned),
                          Nm * kPixtralOutHiddenSize * sizeof(uint16_t), hipHostMallocDefault) != hipSuccess) {
            std::fprintf(stderr, "[sybila_pixtral_vit] ERROR: hipHostMalloc pinned staging failed\n");
            release();
            return false;
        }
        return true;
    }
};

struct TensorTarget {
    size_t dst_byte_off   = 0;
    size_t expected_elems = 0;
    bool   loaded         = false;
};

std::string canonicalize_pixtral_name(const std::string& raw) {
    std::string s = raw;
    if (s.rfind("mm_embeddings.", 0) == 0) s.erase(0, 14);
    if (s == "vision_language_projection.0.weight") return "vision_language_adapter.w_in.weight";
    if (s == "vision_language_projection.2.weight") return "vision_language_adapter.w_out.weight";
    return s;
}

class PixtralVisionBackend final : public IVisionBackend {
public:
    ~PixtralVisionBackend() override { shutdown(); }

    ModelFamily family() const override { return ModelFamily::kNemoChonk; }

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
        const int step = kPixtralPatchSize * kPixtralSpatialMergeSize; // 28
        const int req_max = (max_size_param > 0) ? max_size_param : manifest.nemochonk.vision_max_size;
        max_image_size_ = std::max(step, ((req_max + step - 1) / step) * step);

        HipDeviceGuard guard(device_id_);
        if (!guard.ok) {
            std::fprintf(stderr, "[sybila_pixtral_vit] ERROR: hipSetDevice(%d) failed\n", device_id_);
            return false;
        }
        if (hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking) != hipSuccess) {
            std::fprintf(stderr, "[sybila_pixtral_vit] ERROR: hipStreamCreateWithFlags failed\n");
            return false;
        }
        if (!rocblas_.init(stream_)) {
            std::fprintf(stderr, "[sybila_pixtral_vit] ERROR: VisionRocBlas::init failed\n");
            cleanup_locked();
            return false;
        }

        // 1. Contiguous GPU weight buffer for all 276 Pixtral BF16 tensors
        size_t w_off = 0;
        auto alloc_slot = [&](size_t elems) -> size_t {
            w_off = align_up(w_off, 256);
            const size_t cur = w_off;
            w_off += elems * sizeof(uint16_t);
            return cur;
        };

        const size_t off_patch_conv = alloc_slot(static_cast<size_t>(kPixtralHiddenSize) * kPixtralPatchDim);
        const size_t off_ln_pre     = alloc_slot(static_cast<size_t>(kPixtralHiddenSize));

        struct BlkOff { size_t an, qkv, wo, fn, w13, w2; };
        BlkOff blk_off[kPixtralDepth];
        for (int l = 0; l < kPixtralDepth; ++l) {
            blk_off[l].an  = alloc_slot(static_cast<size_t>(kPixtralHiddenSize));
            blk_off[l].qkv = alloc_slot(static_cast<size_t>(3 * kPixtralHiddenSize) * kPixtralHiddenSize);
            blk_off[l].wo  = alloc_slot(static_cast<size_t>(kPixtralHiddenSize) * kPixtralHiddenSize);
            blk_off[l].fn  = alloc_slot(static_cast<size_t>(kPixtralHiddenSize));
            blk_off[l].w13 = alloc_slot(static_cast<size_t>(2 * kPixtralIntermediateSize) * kPixtralHiddenSize);
            blk_off[l].w2  = alloc_slot(static_cast<size_t>(kPixtralHiddenSize) * kPixtralIntermediateSize);
        }

        const size_t off_pre_norm = alloc_slot(static_cast<size_t>(kPixtralHiddenSize));
        const size_t off_merger   = alloc_slot(static_cast<size_t>(kPixtralHiddenSize) * kPixtralMergerInDim);
        const size_t off_w_in     = alloc_slot(static_cast<size_t>(kPixtralOutHiddenSize) * kPixtralHiddenSize);
        const size_t off_w_out    = alloc_slot(static_cast<size_t>(kPixtralOutHiddenSize) * kPixtralOutHiddenSize);
        w_.total_bytes = align_up(w_off, 256);

        if (hipMalloc(&w_.base, w_.total_bytes) != hipSuccess || !w_.base) {
            std::fprintf(stderr, "[sybila_pixtral_vit] ERROR: hipMalloc(weights %.1f MiB) failed\n",
                         static_cast<double>(w_.total_bytes) / (1024.0 * 1024.0));
            cleanup_locked();
            return false;
        }
        uint8_t* base_u8 = static_cast<uint8_t*>(w_.base);
        w_.patch_conv_w    = base_u8 + off_patch_conv;
        w_.ln_pre_w        = base_u8 + off_ln_pre;
        w_.pre_proj_norm_w = base_u8 + off_pre_norm;
        w_.patch_merger_w  = base_u8 + off_merger;
        w_.adapter_w_in    = base_u8 + off_w_in;
        w_.adapter_w_out   = base_u8 + off_w_out;
        for (int l = 0; l < kPixtralDepth; ++l) {
            w_.blocks[l].attn_norm_w = base_u8 + blk_off[l].an;
            w_.blocks[l].qkv_w       = base_u8 + blk_off[l].qkv;
            w_.blocks[l].wo_w        = base_u8 + blk_off[l].wo;
            w_.blocks[l].ffn_norm_w  = base_u8 + blk_off[l].fn;
            w_.blocks[l].w13_w       = base_u8 + blk_off[l].w13;
            w_.blocks[l].w2_w        = base_u8 + blk_off[l].w2;
        }

        // 2. Register all 276 checkpoint targets
        std::unordered_map<std::string, TensorTarget> targets;
        targets.reserve(300);
        auto reg = [&](const std::string& name, size_t off, size_t elems) {
            targets[name] = TensorTarget{off, elems, false};
        };
        const size_t qkv_slice_bytes = static_cast<size_t>(kPixtralHiddenSize) * kPixtralHiddenSize * 2;
        const size_t w13_slice_bytes = static_cast<size_t>(kPixtralIntermediateSize) * kPixtralHiddenSize * 2;

        reg("vision_encoder.patch_conv.weight", off_patch_conv, static_cast<size_t>(kPixtralHiddenSize) * kPixtralPatchDim);
        reg("vision_encoder.ln_pre.weight",     off_ln_pre,     static_cast<size_t>(kPixtralHiddenSize));
        for (int l = 0; l < kPixtralDepth; ++l) {
            const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
            reg(p + "attention_norm.weight",  blk_off[l].an,  static_cast<size_t>(kPixtralHiddenSize));
            reg(p + "attention.wq.weight",    blk_off[l].qkv + 0 * qkv_slice_bytes, static_cast<size_t>(kPixtralHiddenSize) * kPixtralHiddenSize);
            reg(p + "attention.wk.weight",    blk_off[l].qkv + 1 * qkv_slice_bytes, static_cast<size_t>(kPixtralHiddenSize) * kPixtralHiddenSize);
            reg(p + "attention.wv.weight",    blk_off[l].qkv + 2 * qkv_slice_bytes, static_cast<size_t>(kPixtralHiddenSize) * kPixtralHiddenSize);
            reg(p + "attention.wo.weight",    blk_off[l].wo,  static_cast<size_t>(kPixtralHiddenSize) * kPixtralHiddenSize);
            reg(p + "ffn_norm.weight",        blk_off[l].fn,  static_cast<size_t>(kPixtralHiddenSize));
            reg(p + "feed_forward.w1.weight", blk_off[l].w13 + 0 * w13_slice_bytes, static_cast<size_t>(kPixtralIntermediateSize) * kPixtralHiddenSize);
            reg(p + "feed_forward.w3.weight", blk_off[l].w13 + 1 * w13_slice_bytes, static_cast<size_t>(kPixtralIntermediateSize) * kPixtralHiddenSize);
            reg(p + "feed_forward.w2.weight", blk_off[l].w2,  static_cast<size_t>(kPixtralHiddenSize) * kPixtralIntermediateSize);
        }
        reg("pre_mm_projector_norm.weight",       off_pre_norm, static_cast<size_t>(kPixtralHiddenSize));
        reg("patch_merger.merging_layer.weight",  off_merger,   static_cast<size_t>(kPixtralHiddenSize) * kPixtralMergerInDim);
        reg("vision_language_adapter.w_in.weight",  off_w_in,   static_cast<size_t>(kPixtralOutHiddenSize) * kPixtralHiddenSize);
        reg("vision_language_adapter.w_out.weight", off_w_out,  static_cast<size_t>(kPixtralOutHiddenSize) * kPixtralOutHiddenSize);

        // 3. Hardened sequential streaming load via SafetensorsIndex + pinned staging
        SafetensorsIndex st;
        std::string st_err;
        if (!st.open(manifest.model_dir, &st_err)) {
            std::fprintf(stderr, "[sybila_pixtral_vit] ERROR: SafetensorsIndex::open failed: %s\n", st_err.c_str());
            cleanup_locked();
            return false;
        }

        struct PendingItem {
            std::string            raw_name;
            TensorTarget*          target;
            const SafetensorEntry* entry;
        };
        std::vector<PendingItem> items;
        items.reserve(targets.size());
        for (const auto& kv : st.tensors()) {
            const std::string canon = canonicalize_pixtral_name(kv.first);
            auto it = targets.find(canon);
            if (it == targets.end() || it->second.loaded) continue;
            const size_t eb = dtype_elem_bytes(kv.second.dtype);
            if ((kv.second.dtype != DType::kBF16 && kv.second.dtype != DType::kFP32 &&
                 kv.second.dtype != DType::kFP16) ||
                kv.second.byte_size != it->second.expected_elems * eb) {
                std::fprintf(stderr, "[sybila_pixtral_vit] ERROR: tensor %s shape/dtype mismatch\n",
                             kv.first.c_str());
                cleanup_locked();
                return false;
            }
            items.push_back(PendingItem{kv.first, &it->second, &kv.second});
        }
        std::sort(items.begin(), items.end(), [](const PendingItem& a, const PendingItem& b) {
            if (a.entry->shard_idx != b.entry->shard_idx) return a.entry->shard_idx < b.entry->shard_idx;
            return a.entry->file_offset < b.entry->file_offset;
        });

        size_t max_dst_bytes = 0;
        for (const auto& item : items) {
            max_dst_bytes = std::max(max_dst_bytes, item.target->expected_elems * sizeof(uint16_t));
        }
        const size_t kStageBytes = std::max<size_t>(64ULL * 1024ULL * 1024ULL, align_up(max_dst_bytes, 4096));
        uint8_t* pinned_stage = nullptr;
        if (hipHostMalloc(reinterpret_cast<void**>(&pinned_stage), kStageBytes, hipHostMallocDefault) != hipSuccess ||
            !pinned_stage) {
            std::fprintf(stderr, "[sybila_pixtral_vit] ERROR: hipHostMalloc(%.1f MiB) failed\n",
                         static_cast<double>(kStageBytes) / (1024.0 * 1024.0));
            cleanup_locked();
            return false;
        }
        std::vector<uint8_t> raw_conv_buf;
        size_t stage_off = 0;
        size_t loaded_count = 0;
        bool io_ok = true;

        for (const auto& item : items) {
            const size_t dst_bytes = item.target->expected_elems * sizeof(uint16_t);
            if (dst_bytes > kStageBytes) { io_ok = false; break; }
            if (stage_off + dst_bytes > kStageBytes) {
                if (hipStreamSynchronize(stream_) != hipSuccess) { io_ok = false; break; }
                stage_off = 0;
            }
            uint8_t* stage_dst = pinned_stage + stage_off;
            if (item.entry->dtype == DType::kBF16) {
                if (!st.read_slice(item.raw_name, 0, dst_bytes, stage_dst, &st_err)) {
                    io_ok = false;
                    break;
                }
            } else {
                raw_conv_buf.resize(static_cast<size_t>(item.entry->byte_size));
                if (!st.read_slice(item.raw_name, 0, item.entry->byte_size, raw_conv_buf.data(), &st_err) ||
                    !convert_tensor_to_bf16(raw_conv_buf.data(), item.entry->dtype,
                                            reinterpret_cast<uint16_t*>(stage_dst),
                                            item.target->expected_elems)) {
                    io_ok = false;
                    break;
                }
            }
            if (hipMemcpyAsync(base_u8 + item.target->dst_byte_off, stage_dst, dst_bytes,
                               hipMemcpyHostToDevice, stream_) != hipSuccess) {
                io_ok = false;
                break;
            }
            stage_off = align_up(stage_off + dst_bytes, 256);
            item.target->loaded = true;
            ++loaded_count;
        }
        if (hipStreamSynchronize(stream_) != hipSuccess) io_ok = false;
        (void)hipHostFree(pinned_stage);

        if (!io_ok || loaded_count != targets.size()) {
            std::fprintf(stderr, "[sybila_pixtral_vit] ERROR: loaded %zu/%zu tensors (io_ok=%d %s)\n",
                         loaded_count, targets.size(), io_ok ? 1 : 0, st_err.c_str());
            cleanup_locked();
            return false;
        }

        // 4. PRE-ALLOCATE VisionScratch ONCE (ZERO runtime hipMalloc/hipFree stalls!)
        const int max_side_patches = max_image_size_ / kPixtralPatchSize;
        if (!scratch_.allocate_once(max_side_patches * max_side_patches)) {
            cleanup_locked();
            return false;
        }

        loaded_ = true;
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
            "[sybila_pixtral_vit] Loaded %zu tensors (%.1f MiB weights + %.1f MiB pre-alloc scratch) on GPU %d in %.1f ms (max_img=%d)\n",
            loaded_count,
            static_cast<double>(w_.total_bytes) / (1024.0 * 1024.0),
            static_cast<double>(scratch_.total_bytes) / (1024.0 * 1024.0),
            device_id_, ms, max_image_size_);
        return true;
    }

    VisionEncodeOutput encode_images(
        const std::vector<std::vector<uint8_t>>& raw_images,
        VisionEmbeddingCache& cache) override
    {
        VisionEncodeOutput out;
        if (raw_images.empty()) { out.ok = true; return out; }

        int max_img_sz = kPixtralMaxImageSize;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!loaded_) { out.error = "Pixtral vision encoder not loaded"; return out; }
            max_img_sz = max_image_size_;
        }

        struct WorkItem {
            Digest256       digest = kZeroDigest256;
            VisionCacheKey  ckey;
            VisionImageGrid grid;
            std::shared_ptr<const VisionCacheValue> hit;
            std::vector<uint16_t> patches_bf16;
        };
        std::vector<WorkItem> work(raw_images.size());

        // Phase 1 (LOCK-FREE CPU): 256-bit hash + 64-slot shared LRU probe
        bool any_miss = false;
        for (size_t i = 0; i < raw_images.size(); ++i) {
            if (raw_images[i].empty()) {
                out.error = "Empty raw image buffer at index " + std::to_string(i);
                return out;
            }
            work[i].digest = compute_digest_256(raw_images[i].data(), raw_images[i].size(), 0x5649543330ULL);
            work[i].ckey   = VisionCacheKey{work[i].digest, ModelFamily::kNemoChonk, max_img_sz};
            work[i].hit    = cache.get(work[i].ckey);
            if (work[i].hit) {
                work[i].grid = work[i].hit->grid;
                out.cache_hits += 1;
            } else {
                any_miss = true;
            }
        }

        // Phase 2 (LOCK-FREE CPU outside GPU mutex): decode + OpenCV bicubic resize + normalize + pack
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
                work[i].grid = compute_pixtral_image_grid(w, h, max_img_sz);
                resize_normalize_pack_pixtral_patches(rgb.data(), w, h, work[i].grid, work[i].patches_bf16);
            }
        }

        // Phase 3 (UNDER GPU LOCK): Strictly 1-image-at-a-time deterministic forward
        if (any_miss) {
            std::lock_guard<std::mutex> lk(mu_);
            if (!loaded_) { out.error = "Pixtral vision encoder unloaded concurrently"; return out; }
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
                if (!run_single_image_gpu_locked(work[i].patches_bf16.data(), work[i].grid,
                                                 embeds, out.error, nullptr)) {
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

    VisionEncodeOutput encode_normalized_chw_bf16(
        const uint16_t* chw_bf16, int height, int width, VisionDebugDump* debug_out) override
    {
        VisionEncodeOutput out;
        if (!chw_bf16 || height <= 0 || width <= 0 ||
            (height % (kPixtralPatchSize * kPixtralSpatialMergeSize)) != 0 ||
            (width % (kPixtralPatchSize * kPixtralSpatialMergeSize)) != 0) {
            out.error = "Invalid CHW dimensions (must be positive multiples of 28)";
            return out;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (!loaded_) { out.error = "Pixtral vision encoder not loaded"; return out; }
        HipDeviceGuard guard(device_id_);
        if (!guard.ok) { out.error = "hipSetDevice failed"; return out; }

        VisionImageGrid grid;
        grid.grid_t   = 1;
        grid.grid_h   = height / kPixtralPatchSize;
        grid.grid_w   = width / kPixtralPatchSize;
        grid.merged_h = grid.grid_h / kPixtralSpatialMergeSize;
        grid.merged_w = grid.grid_w / kPixtralSpatialMergeSize;

        const size_t n_patches = static_cast<size_t>(grid.patch_tokens());
        std::vector<uint16_t> patches(n_patches * kPixtralPatchDim);
        const size_t hw = static_cast<size_t>(height) * static_cast<size_t>(width);
        const size_t pp = static_cast<size_t>(kPixtralPatchSize) * static_cast<size_t>(kPixtralPatchSize);
        for (int pr = 0; pr < grid.grid_h; ++pr) {
            for (int pc = 0; pc < grid.grid_w; ++pc) {
                uint16_t* dst = patches.data() +
                                (static_cast<size_t>(pr) * static_cast<size_t>(grid.grid_w) +
                                 static_cast<size_t>(pc)) * kPixtralPatchDim;
                for (int c = 0; c < 3; ++c) {
                    const uint16_t* cplane = chw_bf16 + static_cast<size_t>(c) * hw;
                    for (int dy = 0; dy < kPixtralPatchSize; ++dy) {
                        const uint16_t* srow = cplane +
                            static_cast<size_t>(pr * kPixtralPatchSize + dy) * static_cast<size_t>(width) +
                            static_cast<size_t>(pc * kPixtralPatchSize);
                        std::memcpy(dst + static_cast<size_t>(c) * pp +
                                    static_cast<size_t>(dy) * kPixtralPatchSize,
                                    srow, kPixtralPatchSize * sizeof(uint16_t));
                    }
                }
            }
        }

        if (!run_single_image_gpu_locked(patches.data(), grid, out.merged_embeds_bf16,
                                         out.error, debug_out)) {
            return out;
        }
        out.grids.push_back(grid);
        out.digests.push_back(compute_digest_256(reinterpret_cast<const uint8_t*>(chw_bf16),
                                                 3ULL * hw * sizeof(uint16_t), 0x43485730ULL));
        out.ok = true;
        return out;
    }

private:
    mutable std::mutex mu_;
    bool           loaded_         = false;
    int            device_id_      = 0;
    int            max_image_size_ = kPixtralMaxImageSize;
    hipStream_t    stream_         = nullptr;
    VisionRocBlas  rocblas_;
    PixtralWeights w_;
    PixtralScratch scratch_;

    void cleanup_locked() {
        HipDeviceGuard guard(device_id_);
        if (stream_) (void)hipStreamSynchronize(stream_);
        rocblas_.destroy();
        scratch_.release();
        if (w_.base) { (void)hipFree(w_.base); w_.base = nullptr; }
        w_ = PixtralWeights{};
        if (stream_) { (void)hipStreamDestroy(stream_); stream_ = nullptr; }
        loaded_ = false;
    }

    bool run_single_image_gpu_locked(
        const uint16_t* patches_bf16,
        const VisionImageGrid& grid,
        std::vector<uint16_t>& out_embeds_bf16,
        std::string& err,
        VisionDebugDump* debug_out)
    {
        const int n_patches = grid.patch_tokens();
        const int n_merged  = grid.merged_tokens();
        if (n_patches <= 0 || n_merged <= 0 || n_patches > scratch_.cap_patches) {
            err = "Pixtral image patch count exceeds pre-allocated VisionScratch";
            return false;
        }

        std::vector<float> h_cos, h_sin;
        precompute_pixtral_rope_2d(grid.grid_h, grid.grid_w, h_cos, h_sin,
                                   kPixtralHeadDim, kPixtralRopeTheta);
        std::memcpy(scratch_.h_patches_pinned, patches_bf16,
                    static_cast<size_t>(n_patches) * kPixtralPatchDim * sizeof(uint16_t));
        std::memcpy(scratch_.h_cos_pinned, h_cos.data(), h_cos.size() * sizeof(float));
        std::memcpy(scratch_.h_sin_pinned, h_sin.data(), h_sin.size() * sizeof(float));

        hipStream_t s = stream_;
        if (hipMemcpyAsync(scratch_.d_patches, scratch_.h_patches_pinned,
                           static_cast<size_t>(n_patches) * kPixtralPatchDim * sizeof(uint16_t),
                           hipMemcpyHostToDevice, s) != hipSuccess ||
            hipMemcpyAsync(scratch_.d_cos, scratch_.h_cos_pinned,
                           h_cos.size() * sizeof(float), hipMemcpyHostToDevice, s) != hipSuccess ||
            hipMemcpyAsync(scratch_.d_sin, scratch_.h_sin_pinned,
                           h_sin.size() * sizeof(float), hipMemcpyHostToDevice, s) != hipSuccess) {
            err = "H2D copy failed in PixtralVisionBackend";
            (void)hipStreamSynchronize(s);
            return false;
        }

        // patch_conv -> ln_pre
        if (!rocblas_.gemm_bf16_nt(scratch_.d_patches, w_.patch_conv_w, scratch_.d_h,
                                   n_patches, kPixtralHiddenSize, kPixtralPatchDim)) {
            err = "Pixtral patch_conv GEMM failed";
            (void)hipStreamSynchronize(s);
            return false;
        }
        sybila_vision_rmsnorm_bf16(
            scratch_.d_h, w_.ln_pre_w, scratch_.d_h,
            n_patches, kPixtralHiddenSize, kPixtralRmsNormEps, s);

        if (debug_out) {
            debug_out->after_ln_pre.resize(static_cast<size_t>(n_patches) * kPixtralHiddenSize);
            (void)hipMemcpyAsync(debug_out->after_ln_pre.data(), scratch_.d_h,
                                 debug_out->after_ln_pre.size() * 2, hipMemcpyDeviceToHost, s);
        }

        // 30 Pixtral Vision Transformer Blocks
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kPixtralHeadDim));
        for (int l = 0; l < kPixtralDepth; ++l) {
            const auto& blk = w_.blocks[l];

            sybila_vision_rmsnorm_bf16(
                scratch_.d_h, blk.attn_norm_w, scratch_.d_norm,
                n_patches, kPixtralHiddenSize, kPixtralRmsNormEps, s);

            if (!rocblas_.gemm_bf16_nt(scratch_.d_norm, blk.qkv_w, scratch_.d_qkv,
                                       n_patches, 3 * kPixtralHiddenSize, kPixtralHiddenSize)) {
                err = "Pixtral qkv GEMM failed";
                (void)hipStreamSynchronize(s);
                return false;
            }

            sybila_vision_qkv_rope_split_bf16(
                scratch_.d_qkv, nullptr, scratch_.d_cos, scratch_.d_sin,
                scratch_.d_q, scratch_.d_k, scratch_.d_v,
                n_patches, kPixtralNumHeads, kPixtralHeadDim, /*rope_mode=*/0, s);

            if (n_patches <= 512) {
                sybila_vision_sdpa_varlen_bf16(
                    scratch_.d_q, scratch_.d_k, scratch_.d_v, scratch_.d_attn_out,
                    nullptr, 1, n_patches, kPixtralNumHeads, kPixtralHeadDim, attn_scale, s);
            } else {
                const auto* q_base = static_cast<const uint16_t*>(scratch_.d_q);
                const auto* k_base = static_cast<const uint16_t*>(scratch_.d_k);
                const auto* v_base = static_cast<const uint16_t*>(scratch_.d_v);
                auto*       o_base = static_cast<uint16_t*>(scratch_.d_attn_out);
                const size_t head_elems = static_cast<size_t>(n_patches) * kPixtralHeadDim;
                for (int h = 0; h < kPixtralNumHeads; ++h) {
                    const uint16_t* Qh = q_base + static_cast<size_t>(h) * head_elems;
                    const uint16_t* Kh = k_base + static_cast<size_t>(h) * head_elems;
                    const uint16_t* Vh = v_base + static_cast<size_t>(h) * head_elems;
                    for (int q0 = 0; q0 < n_patches; q0 += PixtralScratch::kSdpaQTile) {
                        const int bq = std::min(PixtralScratch::kSdpaQTile, n_patches - q0);
                        if (!rocblas_.gemm_bf16_nt(
                                Qh + static_cast<size_t>(q0) * kPixtralHeadDim,
                                Kh, scratch_.d_sdpa_scores, bq, n_patches, kPixtralHeadDim, true)) {
                            err = "Pixtral SDPA QK^T GEMM failed";
                            (void)hipStreamSynchronize(s);
                            return false;
                        }
                        sybila_vision_softmax_scale_f32_to_bf16(
                            scratch_.d_sdpa_scores, scratch_.d_sdpa_probs, bq, n_patches, attn_scale, s);
                        if (!rocblas_.gemm_bf16_nn_strided_c(
                                scratch_.d_sdpa_probs, Vh,
                                o_base + static_cast<size_t>(q0) * kPixtralHiddenSize + h * kPixtralHeadDim,
                                bq, kPixtralHeadDim, n_patches, kPixtralHiddenSize)) {
                            err = "Pixtral SDPA PV GEMM failed";
                            (void)hipStreamSynchronize(s);
                            return false;
                        }
                    }
                }
            }

            if (!rocblas_.gemm_bf16_nt(scratch_.d_attn_out, blk.wo_w, scratch_.d_proj_out,
                                       n_patches, kPixtralHiddenSize, kPixtralHiddenSize)) {
                err = "Pixtral wo GEMM failed";
                (void)hipStreamSynchronize(s);
                return false;
            }
            sybila_vision_bias_residual_bf16(
                scratch_.d_proj_out, nullptr, scratch_.d_h, scratch_.d_h,
                n_patches, kPixtralHiddenSize, s);

            // SwiGLU FFN
            sybila_vision_rmsnorm_bf16(
                scratch_.d_h, blk.ffn_norm_w, scratch_.d_norm,
                n_patches, kPixtralHiddenSize, kPixtralRmsNormEps, s);
            if (!rocblas_.gemm_bf16_nt(scratch_.d_norm, blk.w13_w, scratch_.d_gate_up,
                                       n_patches, 2 * kPixtralIntermediateSize, kPixtralHiddenSize)) {
                err = "Pixtral w13 GEMM failed";
                (void)hipStreamSynchronize(s);
                return false;
            }
            sybila_vision_swiglu_bf16(
                scratch_.d_gate_up, scratch_.d_swiglu, n_patches, kPixtralIntermediateSize, s);
            if (!rocblas_.gemm_bf16_nt(scratch_.d_swiglu, blk.w2_w, scratch_.d_proj_out,
                                       n_patches, kPixtralHiddenSize, kPixtralIntermediateSize)) {
                err = "Pixtral w2 GEMM failed";
                (void)hipStreamSynchronize(s);
                return false;
            }
            sybila_vision_bias_residual_bf16(
                scratch_.d_proj_out, nullptr, scratch_.d_h, scratch_.d_h,
                n_patches, kPixtralHiddenSize, s);

            if (debug_out && l == 0) {
                debug_out->after_layer0.resize(static_cast<size_t>(n_patches) * kPixtralHiddenSize);
                (void)hipMemcpyAsync(debug_out->after_layer0.data(), scratch_.d_h,
                                     debug_out->after_layer0.size() * 2, hipMemcpyDeviceToHost, s);
            }
        }

        if (debug_out) {
            debug_out->vit_out.resize(static_cast<size_t>(n_patches) * kPixtralHiddenSize);
            (void)hipMemcpyAsync(debug_out->vit_out.data(), scratch_.d_h,
                                 debug_out->vit_out.size() * 2, hipMemcpyDeviceToHost, s);
        }

        // pre_mm_projector_norm -> 2x2 PatchMerger -> VisionLanguageAdapter
        sybila_vision_rmsnorm_bf16(
            scratch_.d_h, w_.pre_proj_norm_w, scratch_.d_norm,
            n_patches, kPixtralHiddenSize, kPixtralRmsNormEps, s);
        sybila_vision_patch_merge_unfold_bf16(
            scratch_.d_norm, scratch_.d_unfolded, grid.grid_h, grid.grid_w, kPixtralHiddenSize, s);
        if (!rocblas_.gemm_bf16_nt(scratch_.d_unfolded, w_.patch_merger_w, scratch_.d_merged,
                                   n_merged, kPixtralHiddenSize, kPixtralMergerInDim)) {
            err = "Pixtral patch_merger GEMM failed";
            (void)hipStreamSynchronize(s);
            return false;
        }
        if (debug_out) {
            debug_out->after_patch_merger.resize(static_cast<size_t>(n_merged) * kPixtralHiddenSize);
            (void)hipMemcpyAsync(debug_out->after_patch_merger.data(), scratch_.d_merged,
                                 debug_out->after_patch_merger.size() * 2, hipMemcpyDeviceToHost, s);
        }

        if (!rocblas_.gemm_bf16_nt(scratch_.d_merged, w_.adapter_w_in, scratch_.d_vla_inter,
                                   n_merged, kPixtralOutHiddenSize, kPixtralHiddenSize)) {
            err = "Pixtral adapter w_in GEMM failed";
            (void)hipStreamSynchronize(s);
            return false;
        }
        sybila_vision_bias_gelu_bf16(
            scratch_.d_vla_inter, nullptr, scratch_.d_vla_inter,
            n_merged, kPixtralOutHiddenSize, /*gelu_mode=*/0, s);
        if (!rocblas_.gemm_bf16_nt(scratch_.d_vla_inter, w_.adapter_w_out, scratch_.d_vla_out,
                                   n_merged, kPixtralOutHiddenSize, kPixtralOutHiddenSize)) {
            err = "Pixtral adapter w_out GEMM failed";
            (void)hipStreamSynchronize(s);
            return false;
        }

        const size_t out_elems = static_cast<size_t>(n_merged) * kPixtralOutHiddenSize;
        if (hipMemcpyAsync(scratch_.h_out_pinned, scratch_.d_vla_out,
                           out_elems * sizeof(uint16_t), hipMemcpyDeviceToHost, s) != hipSuccess) {
            err = "D2H copy failed in PixtralVisionBackend";
            (void)hipStreamSynchronize(s);
            return false;
        }
        hipError_t sync_err = hipStreamSynchronize(s);
        if (sync_err != hipSuccess) {
            err = std::string("Pixtral HIP sync error: ") + hipGetErrorString(sync_err);
            return false;
        }
        out_embeds_bf16.resize(out_elems);
        std::memcpy(out_embeds_bf16.data(), scratch_.h_out_pinned, out_elems * sizeof(uint16_t));
        return true;
    }
};

} // namespace

std::unique_ptr<IVisionBackend> create_pixtral_vision_backend() {
    return std::make_unique<PixtralVisionBackend>();
}

} // namespace sybila
