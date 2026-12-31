#pragma once

#include "sybila/config.hpp"
#include "sybila/types.hpp"

#include <array>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace sybila {

// ============================================================================
// Unified Vision Constants (All 3 Model Families)
// ============================================================================
constexpr size_t  kVisionLruCapacity         = 64;
constexpr size_t  kVisionMaxRawImageBytes    = 128ULL * 1024ULL * 1024ULL;
constexpr int     kVisionMaxImageDim         = 16384;
constexpr int64_t kVisionMaxImagePixelsCap   = 64LL * 1024LL * 1024LL; // decompression bomb guard

// Pixtral (NemoChonk-95B) constants
constexpr int     kPixtralDepth              = 30;
constexpr int     kPixtralHiddenSize         = 2048;
constexpr int     kPixtralNumHeads           = 16;
constexpr int     kPixtralHeadDim            = 128;
constexpr int     kPixtralIntermediateSize   = 6144;
constexpr int     kPixtralOutHiddenSize      = 3072;
constexpr int     kPixtralPatchSize          = 14;
constexpr int     kPixtralSpatialMergeSize   = 2;
constexpr int     kPixtralPatchDim           = 588;   // 3 * 14 * 14
constexpr int     kPixtralMergerInDim        = 8192;  // 2048 * 4
constexpr int     kPixtralMaxImageSize       = 1540;  // 110 * 14
constexpr int     kPixtralMaxPatches         = 12100; // 110 * 110
constexpr float   kPixtralRmsNormEps         = 1.0e-5f;
constexpr double  kPixtralRopeTheta          = 10000.0;
constexpr float   kPixtralMean[3]            = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float   kPixtralStd[3]             = {0.26862954f, 0.26130258f, 0.27577711f};

// Qwen4 ViT constants
constexpr int     kQwen4VisDepth             = 27;
constexpr int     kQwen4VisHiddenSize        = 1152;
constexpr int     kQwen4VisNumHeads          = 16;
constexpr int     kQwen4VisHeadDim           = 72;
constexpr int     kQwen4VisIntermediateSize  = 4304;
constexpr int     kQwen4VisOutHiddenSize     = 2048;
constexpr int     kQwen4VisPatchSize         = 16;
constexpr int     kQwen4VisTemporalPatchSize = 2;
constexpr int     kQwen4VisSpatialMergeSize  = 2;
constexpr int     kQwen4VisPatchDim          = 1536;  // 3 * 2 * 16 * 16
constexpr int     kQwen4VisMergerInDim       = 4608;  // 1152 * 4
constexpr int     kQwen4VisNumPosEmbeds      = 2304;  // 48 * 48
constexpr int     kQwen4VisGridPerSide       = 48;
constexpr float   kQwen4VisLayerNormEps      = 1.0e-6f;
constexpr double  kQwen4VisRopeTheta         = 10000.0;
constexpr int     kQwen4VisMinPixels         = 65536;
constexpr int     kQwen4VisDefaultMaxPixels  = 1048576;

// DeepSeek-V4.1 ViT constants
constexpr int     kDsv41VisDepth             = 32;
constexpr int     kDsv41VisHiddenSize        = 1024;
constexpr int     kDsv41VisNumHeads          = 16;
constexpr int     kDsv41VisHeadDim           = 64;
constexpr int     kDsv41VisIntermediateSize  = 2816;
constexpr int     kDsv41VisOutHiddenSize     = 5120;
constexpr int     kDsv41VisPatchSize         = 14;
constexpr int     kDsv41VisDownsampleRatio   = 3;
constexpr int     kDsv41VisPatchDim          = 588;   // 3 * 14 * 14
constexpr int     kDsv41VisAlignerInDim      = 9216;  // 1024 * 9
constexpr int     kDsv41VisMaxImageTokens    = 1024;
constexpr int     kDsv41VisMinPixels         = 295936;
constexpr float   kDsv41VisRmsNormEps        = 1.0e-6f;
constexpr double  kDsv41VisRopeTheta         = 10000.0;

constexpr int8_t  kDsv41TokTypeImageStart    = 0;
constexpr int8_t  kDsv41TokTypeImageEnd      = 1;
constexpr int8_t  kDsv41TokTypeImageNewline  = 2;
constexpr int8_t  kDsv41TokTypeImage         = 3;

// ============================================================================
// Unified Image Grid, Output & Debug Dump Types
// ============================================================================
struct VisionImageGrid {
    int grid_t   = 1; // temporal frames (1 for still images)
    int grid_h   = 0; // ViT patch rows
    int grid_w   = 0; // ViT patch cols
    int merged_h = 0; // post-merge feature rows
    int merged_w = 0; // post-merge feature cols

    int patch_tokens()  const noexcept { return grid_t * grid_h * grid_w; }
    int merged_tokens() const noexcept { return grid_t * merged_h * merged_w; }
    // Pixtral seq tokens: merged_h * merged_w [IMG] + (merged_h - 1) [IMG_BREAK] + 1 [IMG_END]
    int pixtral_seq_tokens() const noexcept { return merged_h * (merged_w + 1); }
    // DSV4.1 seq tokens: [IMAGE_START] + merged_h * (merged_w + [IMAGE_NEWLINE]) + [IMAGE_END]
    int dsv41_seq_tokens() const noexcept { return 2 + merged_h * (merged_w + 1); }

    bool operator==(const VisionImageGrid& o) const noexcept {
        return grid_t == o.grid_t && grid_h == o.grid_h && grid_w == o.grid_w &&
               merged_h == o.merged_h && merged_w == o.merged_w;
    }
};

struct VisionEncodeOutput {
    std::vector<uint16_t>        merged_embeds_bf16; // concatenated [total_vis_rows * llm_hidden] BF16
    std::vector<VisionImageGrid> grids;
    std::vector<Digest256>       digests;
    Digest256                    combined_mm_tag = kZeroDigest256;
    int                          cache_hits      = 0;
    bool                         ok              = false;
    std::string                  error;
};

struct VisionDebugDump {
    std::vector<uint16_t> after_ln_pre;
    std::vector<uint16_t> after_layer0;
    std::vector<uint16_t> vit_out;
    std::vector<uint16_t> after_patch_merger;
};

// ============================================================================
// Shared 64-Slot Thread-Safe VisionEmbeddingCache LRU (src/vision/vision_cache.cpp)
// ============================================================================
struct VisionCacheKey {
    Digest256   digest      = kZeroDigest256;
    ModelFamily family      = ModelFamily::kUnknown;
    int         size_param  = 0; // max_image_size (Pixtral) / max_pixels (Qwen4) / max_tokens (DSV4.1)

    bool operator==(const VisionCacheKey& o) const noexcept {
        return digest == o.digest && family == o.family && size_param == o.size_param;
    }
};

struct VisionCacheKeyHash {
    size_t operator()(const VisionCacheKey& k) const noexcept {
        uint64_t h = k.digest[0] ^ (k.digest[1] * 0x9E3779B97F4A7C15ULL) ^
                     (k.digest[2] * 0xBF58476D1CE4E5B9ULL) ^
                     (k.digest[3] * 0x94D049BB133111EBULL) ^
                     (static_cast<uint64_t>(k.family) << 32) ^
                     static_cast<uint64_t>(static_cast<uint32_t>(k.size_param));
        return static_cast<size_t>(splitmix64(h));
    }
};

struct VisionCacheValue {
    VisionImageGrid grid;
    std::vector<uint16_t> embeds_bf16;
};

class VisionEmbeddingCache {
public:
    explicit VisionEmbeddingCache(size_t capacity = kVisionLruCapacity);

    std::shared_ptr<const VisionCacheValue> get(const VisionCacheKey& key);
    void put(const VisionCacheKey& key, VisionImageGrid grid, std::vector<uint16_t> embeds_bf16);
    void clear();
    size_t size() const;
    uint64_t hits() const;
    uint64_t misses() const;

private:
    struct Entry {
        VisionCacheKey key;
        std::shared_ptr<const VisionCacheValue> value;
    };

    size_t capacity_ = kVisionLruCapacity;
    mutable std::mutex mu_;
    std::list<Entry> lru_;
    std::unordered_map<VisionCacheKey, std::list<Entry>::iterator, VisionCacheKeyHash> map_;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
};

// ============================================================================
// Pure-CPU Lock-Free Image Decode, Resize & Token Expansion (0% GPU!)
// Implemented in src/vision/vision_cache.cpp
// ============================================================================

// Security-hardened image URI decoder (Audit Fix Q3!):
//   - HTTP default (`allow_local_files == false`): ONLY accepts `data:image/<fmt>;base64,<b64>`!
//     Strictly rejects `file://`, local `/` paths, `http://`, `https://`, non-base64 data URIs!
//   - CLI/test opt-in (`allow_local_files == true`): also allows `file://` and local paths.
bool decode_image_data_uri(
    const std::string& url,
    std::vector<uint8_t>& out_bytes,
    std::string* err = nullptr,
    bool allow_local_files = false);

// Lock-free CPU Google Wuffs v0.4 memory-safe decode (PNG, JPEG, GIF, BMP, WebP)
// with pre-allocation decompression-bomb guard (raw <= 128 MiB, w,h <= 16384, w*h <= 64M pixels)
// + RGBA-over-white RGB compositing!
bool decode_raw_image_to_rgb(
    const std::vector<uint8_t>& raw_bytes,
    std::vector<uint8_t>& out_rgb,
    int& out_w,
    int& out_h,
    std::string* err = nullptr);

// Separable Keys(-0.75) bicubic (OpenCV cv2.INTER_CUBIC, unclamped float32, Pixtral)
void resize_rgb_bicubic_opencv(
    const uint8_t* src_rgb, int src_w, int src_h,
    std::vector<float>& dst_rgb, int dst_w, int dst_h);

// Separable antialiased Keys(-0.5) bicubic (PIL/PyTorch bicubic, clamped [0,255], Qwen4/DSV4.1)
void resize_rgb_bicubic_pil(
    const uint8_t* src_rgb, int src_w, int src_h,
    std::vector<float>& dst_rgb, int dst_w, int dst_h);

// --- Pixtral (NemoChonk) CPU Helpers ---
VisionImageGrid compute_pixtral_image_grid(
    int orig_w, int orig_h,
    int max_image_size     = kPixtralMaxImageSize,
    int patch_size         = kPixtralPatchSize,
    int spatial_merge_size = kPixtralSpatialMergeSize);

bool expand_pixtral_image_tokens(
    const std::vector<int32_t>& unexpanded_ids,
    const std::vector<VisionImageGrid>& grids,
    const std::vector<Digest256>& digests,
    std::vector<int32_t>& out_expanded_ids,
    std::vector<int32_t>& out_vis_map,
    std::vector<ImageHashSpan>& out_spans,
    int32_t img_token_id = 10,
    int32_t img_break_id = 12,
    int32_t img_end_id   = 13);

void precompute_pixtral_rope_2d(
    int grid_h, int grid_w,
    std::vector<float>& out_cos,
    std::vector<float>& out_sin,
    int head_dim = kPixtralHeadDim,
    double theta = kPixtralRopeTheta);

void resize_normalize_pack_pixtral_patches(
    const uint8_t* src_rgb, int src_w, int src_h,
    const VisionImageGrid& grid,
    std::vector<uint16_t>& out_patches_bf16,
    int patch_size = kPixtralPatchSize);

// --- Qwen4 ViT CPU Helpers ---
bool compute_qwen4_smart_resize(
    int orig_h, int orig_w,
    int min_pixels, int max_pixels,
    VisionImageGrid& out_grid,
    std::string* err = nullptr);

bool expand_qwen4_vision_tokens_and_mrope(
    const std::vector<int32_t>& unexpanded_ids,
    const std::vector<VisionImageGrid>& grids,
    const std::vector<Digest256>& digests,
    std::vector<int32_t>& out_expanded_ids,
    std::vector<int32_t>& out_vis_map,
    std::vector<int64_t>& out_mrope_pos_3d,
    int64_t& out_mrope_delta,
    std::vector<ImageHashSpan>& out_spans,
    int32_t img_token_id = 248056);

// --- DeepSeek-V4.1 ViT CPU Helpers ---
bool compute_dsv41_resized_grid(
    int orig_w, int orig_h,
    int max_image_tokens, int min_pixels,
    VisionImageGrid& out_grid,
    std::string* err = nullptr,
    int patch_size = kDsv41VisPatchSize,
    int downsample_ratio = kDsv41VisDownsampleRatio);

std::vector<int8_t> build_dsv41_image_token_types(int merged_h, int merged_w);

bool expand_dsv41_image_tokens(
    const std::vector<int32_t>& unexpanded_ids,
    const std::vector<VisionImageGrid>& grids,
    const std::vector<Digest256>& digests,
    std::vector<int32_t>& out_expanded_ids,
    std::vector<int32_t>& out_vis_map,
    std::vector<ImageHashSpan>& out_spans,
    int32_t img_token_id = 129264);

// ============================================================================
// Internal Backend Plugin Interface (Implemented by pixtral_vit / qwen4_vit / dsv41_vit)
// ============================================================================
class IVisionBackend {
public:
    virtual ~IVisionBackend() = default;
    virtual ModelFamily family() const = 0;
    virtual bool init(const ModelManifest& manifest, int device_id, int max_size_param) = 0;
    virtual void shutdown() = 0;
    virtual bool is_loaded() const = 0;
    virtual VisionEncodeOutput encode_images(
        const std::vector<std::vector<uint8_t>>& raw_images,
        VisionEmbeddingCache& cache) = 0;
    virtual VisionEncodeOutput encode_normalized_chw_bf16(
        const uint16_t* chw_bf16, int height, int width, VisionDebugDump* debug_out) {
        (void)chw_bf16; (void)height; (void)width; (void)debug_out;
        VisionEncodeOutput out;
        out.error = "encode_normalized_chw_bf16 not supported for this vision backend";
        return out;
    }
};

// Backend factory symbols (implemented in pixtral_vit.cpp, qwen4_vit.cpp, dsv41_vit.cpp)
std::unique_ptr<IVisionBackend> create_pixtral_vision_backend();
std::unique_ptr<IVisionBackend> create_qwen4_vision_backend();
std::unique_ptr<IVisionBackend> create_dsv41_vision_backend();

// ============================================================================
// Unified Multimodal VisionFrontend (Pre-allocated BEFORE engine.init()!)
// ============================================================================
class VisionFrontend {
public:
    VisionFrontend();
    ~VisionFrontend();
    VisionFrontend(const VisionFrontend&) = delete;
    VisionFrontend& operator=(const VisionFrontend&) = delete;

    // Initializes the family-appropriate ViT + pre-allocates VisionScratch ONCE on `device_id`.
    // Call strictly BEFORE SybilaEngine::init() so KV auto-sizing cleanly accounts for Vision VRAM!
    bool init(const ModelManifest& manifest,
              int device_id = 0,
              int max_size_param = 0);

    void shutdown();
    bool is_loaded() const;
    ModelFamily family() const noexcept { return manifest_.family; }

    void clear_cache() { cache_.clear(); }
    size_t cache_size() const { return cache_.size(); }
    uint64_t cache_hits() const { return cache_.hits(); }
    uint64_t cache_misses() const { return cache_.misses(); }

    VisionEncodeOutput encode_images(const std::vector<std::vector<uint8_t>>& raw_images);

    VisionEncodeOutput encode_pixtral_normalized_chw_bf16(
        const uint16_t* chw_bf16, int height, int width, VisionDebugDump* debug_out = nullptr);

    // One-stop unified multimodal prompt preparation for sybila_server & sybila_bench!
    // Decodes image URIs (strictly data:image/...;base64,... when allow_local_files=false),
    // encodes through 64-slot LRU + ViT, expands tokens + vis_map + M-RoPE + prefix-local mm_tag.
    bool prepare_multimodal_prompt(
        const std::vector<int32_t>& unexpanded_ids,
        const std::vector<std::string>& image_urls,
        std::vector<int32_t>& out_prompt_ids,
        MultimodalInput& out_mm,
        std::string* err = nullptr,
        bool allow_local_files = false);

private:
    ModelManifest manifest_;
    VisionEmbeddingCache cache_{kVisionLruCapacity};
    std::unique_ptr<IVisionBackend> backend_;
};

// Shared dynamic librocblas.so.5 helper for all 3 ViT backends (GPU builds only)
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

struct VisionRocBlas {
    void* lib = nullptr;
    void* handle = nullptr;
    void* fn_destroy = nullptr;
    void* fn_gemm_ex = nullptr;

    bool init(hipStream_t stream);
    void destroy();

    // Row-major C[M, N] = A[M, K] @ B[N, K]^T (BF16 in, BF16 or FP32 out, FP32 accumulate)
    bool gemm_bf16_nt(const void* A, const void* B, void* C,
                      int M, int N, int K, bool out_f32 = false) const;

    // Row-major C[M, N] (stride ldc_rm) = A[M, K] @ B[K, N] (Tiled-MFMA SDPA P @ V)
    bool gemm_bf16_nn_strided_c(const void* A, const void* B, void* C,
                                int M, int N, int K, int ldc_rm) const;
};
#endif

} // namespace sybila
