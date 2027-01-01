// sybila_core Model Backend: Qwen4-35B-A3B-FP8
// 40 Decoder Layers (30 GatedDeltaNet + 10 Full Attn/QSA), 4-Stream HyperConnections,
// L1 128-Shard FP8 PLE (NUMA host-mapped or VRAM), FP8 [128,128] MoE + BF16 Shared Expert, MTP-1.

#include "models/qwen4/qwen4_arch.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

#ifdef __linux__
#include <errno.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE 14
#endif
#ifndef MPOL_PREFERRED
#define MPOL_PREFERRED 1
#endif
#endif

namespace sybila {

namespace {

inline constexpr bool is_full_attn_layer(int l) noexcept {
    return ((l + 1) % 4) == 0;
}
inline constexpr int linear_layer_ordinal(int l) noexcept {
    return l - (l / 4);
}
inline constexpr int full_attn_layer_ordinal(int l) noexcept {
    return l / 4;
}

inline size_t align_up(size_t n, size_t a) noexcept {
    return (n + a - 1) & ~(a - 1);
}

inline int gdn_in_proj_rows(int tp) noexcept {
    const int raw = (2 * Qwen4Arch::kGdnKeyDim + 2 * Qwen4Arch::kGdnValDim +
                     2 * Qwen4Arch::kGdnNumVHeads) / tp;
    return (raw + 15) & ~15;
}

inline int attn_kv_heads_local(int tp) noexcept {
    return (Qwen4Arch::kAttnNumKvHeads >= tp) ? (Qwen4Arch::kAttnNumKvHeads / tp) : 1;
}

inline int attn_kv_head_id(int rank, int tp) noexcept {
    return (tp <= Qwen4Arch::kAttnNumKvHeads) ? rank : ((rank * Qwen4Arch::kAttnNumKvHeads) / tp);
}

inline int attn_qkv_rows(int tp) noexcept {
    const int qh = Qwen4Arch::kAttnNumQHeads / tp;
    const int kvh = attn_kv_heads_local(tp);
    return qh * (2 * Qwen4Arch::kAttnHeadDim) + 2 * kvh * Qwen4Arch::kAttnHeadDim;
}

inline int moe_scale_n_blocks(int inter_local) noexcept {
    return (inter_local >= Qwen4Arch::kFp8BlockSize) ? (inter_local / Qwen4Arch::kFp8BlockSize) : 1;
}

inline int choose_attn_splits(bool is_prefill, int max_ctx_len) noexcept {
    if (is_prefill) return 1;
    if (max_ctx_len <= 256) return 1;
    if (max_ctx_len <= 1024) return 4;
    return 8;
}

inline uint16_t f32_to_bf16_rne_cpu(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32_cpu(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float f16_to_f32_cpu(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            const float v = std::ldexp(static_cast<float>(m), -24);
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

void convert_to_bf16_cpu(const uint8_t* src, DType dt, uint16_t* dst, size_t n) {
    if (dt == DType::kBF16) {
        std::memcpy(dst, src, n * 2);
    } else if (dt == DType::kFP32) {
        const auto* fp = reinterpret_cast<const float*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_rne_cpu(fp[i]);
    } else if (dt == DType::kFP16) {
        const auto* hp = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_rne_cpu(f16_to_f32_cpu(hp[i]));
    } else {
        std::memset(dst, 0, n * 2);
    }
}

void convert_to_f32_cpu(const uint8_t* src, DType dt, float* dst, size_t n) {
    if (dt == DType::kFP32) {
        std::memcpy(dst, src, n * 4);
    } else if (dt == DType::kBF16) {
        const auto* bp = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32_cpu(bp[i]);
    } else if (dt == DType::kFP16) {
        const auto* hp = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = f16_to_f32_cpu(hp[i]);
    } else {
        std::memset(dst, 0, n * 4);
    }
}

template <typename T>
void hip_free_ptr(T*& p) {
    if (p != nullptr) {
        (void)hipFree(p);
        p = nullptr;
    }
}

void* gpu_alloc(size_t bytes, bool zero, int rank, const char* tag) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    const hipError_t err = hipMalloc(&p, bytes);
    if (err != hipSuccess || p == nullptr) {
        std::fprintf(stderr, "[sybila][qwen4] ERROR: rank %d hipMalloc(%s, %.2f MiB) failed: %s\n",
                     rank, tag ? tag : "buf",
                     static_cast<double>(bytes) / (1024.0 * 1024.0),
                     hipGetErrorString(err));
        return nullptr;
    }
    if (zero) (void)hipMemset(p, 0, bytes);
    return p;
}

inline void bf16_gemm(
    GpuContext& ctx, int rank,
    const void* A_bf16, const void* B_bf16, void* C_out,
    int M, int N, int K,
    bool out_is_f32, bool nt_weights,
    hipStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M <= 32) {
        sybila_gemm_bf16_small_m(
            A_bf16, B_bf16, C_out, M, N, K,
            out_is_f32 ? 1 : 0, nt_weights ? 1 : 0, stream);
    } else {
        ctx.rocblas[rank].set_stream(stream);
        ctx.rocblas[rank].gemm_bf16_nt(A_bf16, B_bf16, C_out, M, N, K, out_is_f32);
    }
}

bool check_tensor_entry(const SafetensorsIndex& ckpt, const std::string& name,
                        std::initializer_list<int64_t> expected_shape,
                        DType req_dtype = DType::kUnknown)
{
    const SafetensorEntry* e = ckpt.find(name);
    if (!e) {
        std::fprintf(stderr, "[sybila][qwen4] MANIFEST FAIL: Missing '%s'\n", name.c_str());
        return false;
    }
    if (req_dtype != DType::kUnknown && e->dtype != req_dtype) {
        std::fprintf(stderr, "[sybila][qwen4] MANIFEST FAIL: '%s' unexpected dtype\n", name.c_str());
        return false;
    }
    if (e->shape.size() != expected_shape.size()) {
        std::fprintf(stderr, "[sybila][qwen4] MANIFEST FAIL: '%s' rank=%zu != %zu\n",
                     name.c_str(), e->shape.size(), expected_shape.size());
        return false;
    }
    size_t i = 0;
    for (int64_t d : expected_shape) {
        if (e->shape[i] != d) {
            std::fprintf(stderr, "[sybila][qwen4] MANIFEST FAIL: '%s' dim[%zu]=%lld != %lld\n",
                         name.c_str(), i, static_cast<long long>(e->shape[i]),
                         static_cast<long long>(d));
            return false;
        }
        ++i;
    }
    return true;
}

bool verify_hc_manifest(const SafetensorsIndex& ckpt, const std::string& pfx, bool has_inj) {
    bool ok = true;
    ok &= check_tensor_entry(ckpt, pfx + "hc_norm.weight", {Qwen4Arch::kHcHiddenSize});
    ok &= check_tensor_entry(ckpt, pfx + "input_mix_weight_down.weight",
                             {Qwen4Arch::kHcLowrank, Qwen4Arch::kHcHiddenSize});
    ok &= check_tensor_entry(ckpt, pfx + "input_mix_weight_up.weight",
                             {Qwen4Arch::kHcHiddenSize, Qwen4Arch::kHcLowrank});
    if (has_inj) {
        ok &= check_tensor_entry(ckpt, pfx + "block_inject_weight.weight",
                                 {Qwen4Arch::kHcCount, Qwen4Arch::kHcHiddenSize});
    }
    return ok;
}

bool verify_full_attn_manifest(const SafetensorsIndex& ckpt, const std::string& pfx) {
    bool ok = true;
    ok &= check_tensor_entry(ckpt, pfx + "self_attn.q_proj.weight", {8192, Qwen4Arch::kHiddenSize});
    ok &= check_tensor_entry(ckpt, pfx + "self_attn.k_proj.weight", {512, Qwen4Arch::kHiddenSize});
    ok &= check_tensor_entry(ckpt, pfx + "self_attn.v_proj.weight", {512, Qwen4Arch::kHiddenSize});
    ok &= check_tensor_entry(ckpt, pfx + "self_attn.q_norm.weight", {Qwen4Arch::kAttnHeadDim});
    ok &= check_tensor_entry(ckpt, pfx + "self_attn.k_norm.weight", {Qwen4Arch::kAttnHeadDim});
    ok &= check_tensor_entry(ckpt, pfx + "self_attn.o_proj.weight", {Qwen4Arch::kHiddenSize, 4096});
    ok &= check_tensor_entry(ckpt, pfx + "self_attn.indexer.index_qk_proj.weight",
                             {640, Qwen4Arch::kHiddenSize});
    ok &= check_tensor_entry(ckpt, pfx + "self_attn.indexer.q_layernorm.weight",
                             {Qwen4Arch::kQsaIndexerHeadDim});
    ok &= check_tensor_entry(ckpt, pfx + "self_attn.indexer.k_layernorm.weight",
                             {Qwen4Arch::kQsaIndexerHeadDim});
    return ok;
}

bool verify_moe_manifest(const SafetensorsIndex& ckpt, const std::string& pfx) {
    bool ok = true;
    ok &= check_tensor_entry(ckpt, pfx + "mlp.gate.weight",
                             {Qwen4Arch::kNumExperts, Qwen4Arch::kHiddenSize});
    for (int e = 0; e < Qwen4Arch::kNumExperts; ++e) {
        const std::string ep = pfx + "mlp.experts." + std::to_string(e) + ".";
        ok &= check_tensor_entry(ckpt, ep + "gate_proj.weight",
                                 {Qwen4Arch::kMoeInterSize, Qwen4Arch::kHiddenSize}, DType::kFP8_E4M3FN);
        ok &= check_tensor_entry(ckpt, ep + "gate_proj.weight_scale_inv", {4, 16});
        ok &= check_tensor_entry(ckpt, ep + "up_proj.weight",
                                 {Qwen4Arch::kMoeInterSize, Qwen4Arch::kHiddenSize}, DType::kFP8_E4M3FN);
        ok &= check_tensor_entry(ckpt, ep + "up_proj.weight_scale_inv", {4, 16});
        ok &= check_tensor_entry(ckpt, ep + "down_proj.weight",
                                 {Qwen4Arch::kHiddenSize, Qwen4Arch::kMoeInterSize}, DType::kFP8_E4M3FN);
        ok &= check_tensor_entry(ckpt, ep + "down_proj.weight_scale_inv", {16, 4});
        if (!ok) return false;
    }
    ok &= check_tensor_entry(ckpt, pfx + "mlp.shared_expert.gate_proj.weight",
                             {Qwen4Arch::kSharedInterSize, Qwen4Arch::kHiddenSize});
    ok &= check_tensor_entry(ckpt, pfx + "mlp.shared_expert.up_proj.weight",
                             {Qwen4Arch::kSharedInterSize, Qwen4Arch::kHiddenSize});
    ok &= check_tensor_entry(ckpt, pfx + "mlp.shared_expert.down_proj.weight",
                             {Qwen4Arch::kHiddenSize, Qwen4Arch::kSharedInterSize});
    ok &= check_tensor_entry(ckpt, pfx + "mlp.shared_expert_gate.weight",
                             {1, Qwen4Arch::kHiddenSize});
    return ok;
}

enum class StageTag : uint8_t {
    None = 0,
    EmbedPle,
    LinearAttn,
    FullAttn,
    Moe,
    HcAr,
    LmHead,
};

struct RankStageTimer {
    static constexpr int kMaxMarks = 320;
    bool        active = false;
    hipStream_t stream = nullptr;
    int         count  = 0;
    hipEvent_t  events[kMaxMarks] = {};
    StageTag    tags[kMaxMarks]   = {};

    RankStageTimer(bool enable, hipStream_t s) : active(enable), stream(s) {
        if (active) mark(StageTag::None);
    }
    ~RankStageTimer() {
        for (int i = 0; i < count; ++i) {
            if (events[i]) (void)hipEventDestroy(events[i]);
        }
    }
    void mark(StageTag tag) {
        if (!active || count >= kMaxMarks) return;
        if (hipEventCreate(&events[count]) != hipSuccess) {
            active = false;
            return;
        }
        tags[count] = tag;
        (void)hipEventRecord(events[count], stream);
        ++count;
    }
    void finalize(StageProfile* prof) {
        if (!active || !prof || count < 2) return;
        (void)hipStreamSynchronize(stream);
        float total_ms = 0.0f;
        (void)hipEventElapsedTime(&total_ms, events[0], events[count - 1]);
        prof->total_ms += static_cast<double>(total_ms);
        for (int i = 0; i + 1 < count; ++i) {
            float dt = 0.0f;
            (void)hipEventElapsedTime(&dt, events[i], events[i + 1]);
            const double d = static_cast<double>(dt);
            switch (tags[i + 1]) {
                case StageTag::EmbedPle:   prof->embed_ms       += d; break;
                case StageTag::LinearAttn: prof->recurrent_ms   += d; break;
                case StageTag::FullAttn:   prof->attn_ms        += d; break;
                case StageTag::Moe:        prof->moe_ms         += d; break;
                case StageTag::HcAr:       prof->comm_res_ms    += d; break;
                case StageTag::LmHead:     prof->lm_head_ms     += d; break;
                case StageTag::None:       break;
            }
        }
    }
};

} // namespace

// ============================================================================
// Qwen4Arch Static Capabilities & Sizing
// ============================================================================

Qwen4Arch::Qwen4Arch() {
    caps_.family                    = ModelFamily::kQwen4;
    caps_.residual_kind             = ResidualKind::kHyperConnection4;
    caps_.spec_mode                 = SpecMode::kMtp;
    caps_.supports_wide_residual    = false;
    caps_.supports_hyper_connection = true;
    caps_.supports_recurrent_state  = true;
    caps_.supports_mrope            = true;
    caps_.supports_vision           = true;
    caps_.supports_engram           = false;
    caps_.supports_ple              = true;
    caps_.supports_dual_stream      = true;
    caps_.supports_track_a_cumask   = false;
    caps_.has_sparse_attention      = true;
    caps_.sparse_budget             = kQsaBudget;
    caps_.default_spec_k            = 0;
    caps_.kv_block_size             = kKvBlockSize;
    caps_.mtp_state_dim             = kHcHiddenSize; // 8192
    caps_.pp_act_dim                = kHcHiddenSize; // 8192 BF16 (4-stream HC)
    caps_.swa_replay_tokens         = 0;
}

const ModelCapabilities& Qwen4Arch::capabilities() const {
    return caps_;
}

size_t Qwen4Arch::kv_bytes_per_block(const EngineConfig& cfg, const ModelManifest& /*m*/) const {
    const int tp = (cfg.tp_size > 0) ? cfg.tp_size : 1;
    const int pp = (cfg.pp_size > 0) ? cfg.pp_size : 1;
    const size_t kv_tok_bytes = cfg.kv_quant
        ? static_cast<size_t>(kKvNvfp4TokBytes)
        : (static_cast<size_t>(kAttnHeadDim) * sizeof(uint16_t));
    const size_t per_layer_kv = 2ULL * static_cast<size_t>(attn_kv_heads_local(tp)) *
                                static_cast<size_t>(kKvBlockSize) * kv_tok_bytes;
    const size_t per_layer_qsa = (cfg.max_seq_len > kQsaBudget)
        ? (static_cast<size_t>(kKvBlockSize / kQsaCompressRatio) *
           static_cast<size_t>(kQsaIndexerHeadDim) * sizeof(uint16_t))
        : 0ULL;

    size_t max_stage_bytes = 0;
    for (int s = 0; s < pp; ++s) {
        const StageLayerRange range = layer_range_for_stage(kNumLayers, pp, s);
        size_t fa_in_stage = 0;
        for (int l = range.start; l < range.end; ++l) {
            if (is_full_attn_layer(l)) ++fa_in_stage;
        }
        const bool is_last = (s == pp - 1);
        const size_t kv_layers = fa_in_stage + ((is_last && cfg.load_spec) ? 1ULL : 0ULL);
        const size_t stage_bytes = kv_layers * (per_layer_kv + per_layer_qsa);
        if (stage_bytes > max_stage_bytes) max_stage_bytes = stage_bytes;
    }
    return max_stage_bytes;
}

size_t Qwen4Arch::kv_bytes_per_token(const EngineConfig& cfg, const ModelManifest& m) const {
    return kv_bytes_per_block(cfg, m) / static_cast<size_t>(kKvBlockSize);
}

size_t Qwen4Arch::estimate_non_kv_vram_bytes(const EngineConfig& cfg, const ModelManifest& m) const {
    constexpr size_t kMiB = 1024ULL * 1024ULL;
    constexpr size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    const int tp       = (cfg.tp_size > 0) ? cfg.tp_size : 1;
    const int pp       = (cfg.pp_size > 0) ? cfg.pp_size : 1;
    const int max_reqs = std::max(cfg.max_batch_size, 1);
    const int max_dec  = std::max(max_reqs * (kMaxSpecK + 1), kRingMinRows);
    const int max_toks = std::max({cfg.max_batched_tokens, cfg.prefill_chunk_size, max_dec, kRingMinRows});

    const size_t full_non_ple_w = (36ULL * kGiB) / static_cast<size_t>(tp) + 1536ULL * kMiB;
    const size_t embed_b        = static_cast<size_t>(std::max(m.vocab_size, 1)) * kHiddenSize * 2ULL;
    const size_t lm_mtp_b       = (embed_b / static_cast<size_t>(tp)) +
                                  (cfg.load_spec ? ((1536ULL * kMiB) / static_cast<size_t>(tp)) : 0ULL);
    const size_t layer_w_total  = (full_non_ple_w > embed_b + lm_mtp_b)
        ? (full_non_ple_w - embed_b - lm_mtp_b) : full_non_ple_w;

    const size_t ple_vram_full  = (cfg.load_ple && !cfg.ple_on_host)
        ? ((19ULL * kGiB + 512ULL * kMiB) / static_cast<size_t>(tp))
        : 0ULL;

    const size_t gdn_conv_per_l = static_cast<size_t>(max_reqs) *
        static_cast<size_t>(kStatePoolSlots) * static_cast<size_t>(kGdnConvDim / tp) *
        static_cast<size_t>(kGdnConvStateLen) * sizeof(uint16_t);
    const size_t gdn_ssm_per_l = static_cast<size_t>(max_reqs) *
        static_cast<size_t>(kStatePoolSlots) * static_cast<size_t>(kGdnNumVHeads / tp) *
        static_cast<size_t>(kGdnHeadDim) * static_cast<size_t>(kGdnHeadDim) * sizeof(float);
    const size_t ple_st_full = static_cast<size_t>(max_reqs) * static_cast<size_t>(kStatePoolSlots) *
        (static_cast<size_t>(kHcHiddenSize) * static_cast<size_t>(kPleConvStateLen) * sizeof(uint16_t) +
         static_cast<size_t>(kPleNgramCtxLen) * sizeof(int32_t));
    const size_t qsa_raw_per_l = (cfg.max_seq_len > kQsaBudget)
        ? (static_cast<size_t>(max_reqs) * static_cast<size_t>(kQsaRawRingSlots) *
           static_cast<size_t>(kQsaIndexerHeadDim) * 2ULL)
        : 0ULL;

    int eff_pc = std::max(0, cfg.prefix_cache_slots);
    if (cfg.total_ranks() <= 1 && eff_pc > 4) eff_pc = 4;

    const size_t arena_bytes = extra_arena_bytes(cfg, m, max_toks, max_dec) + 1024ULL * kMiB;
    const size_t headroom = (cfg.total_ranks() >= 2) ? (5ULL * kGiB)
        : ((cfg.load_ple && !cfg.ple_on_host) ? (2ULL * kGiB) : (4608ULL * kMiB));
    const size_t kv_blk_b = kv_bytes_per_block(cfg, m);

    size_t max_stage_vram = 0;
    for (int s = 0; s < pp; ++s) {
        const StageLayerRange range = layer_range_for_stage(kNumLayers, pp, s);
        const bool is_first = (s == 0);
        const bool is_last  = (s == pp - 1);
        const bool owns_ple = range.contains(kPleLayerIdx);

        size_t lin_in_stage = 0, fa_in_stage = 0;
        for (int l = range.start; l < range.end; ++l) {
            if (is_full_attn_layer(l)) ++fa_in_stage;
            else ++lin_in_stage;
        }
        const size_t kv_layers = fa_in_stage + ((is_last && cfg.load_spec) ? 1ULL : 0ULL);

        const size_t stage_w = (pp == 1)
            ? full_non_ple_w
            : ((layer_w_total * static_cast<size_t>(range.count())) / static_cast<size_t>(kNumLayers) +
               ((is_first || (is_last && cfg.load_spec)) ? embed_b : 0ULL) +
               (is_last ? lm_mtp_b : 0ULL));
        const size_t ple_vram = owns_ple ? ple_vram_full : 0ULL;
        const size_t gdn_conv = lin_in_stage * gdn_conv_per_l;
        const size_t gdn_ssm  = lin_in_stage * gdn_ssm_per_l;
        const size_t ple_st   = owns_ple ? ple_st_full : 0ULL;
        const size_t qsa_raw  = kv_layers * qsa_raw_per_l;
        const size_t pc_bytes = static_cast<size_t>(eff_pc) * (
            lin_in_stage * (
                static_cast<size_t>(kGdnConvDim / tp) * kGdnConvStateLen * 2ULL +
                static_cast<size_t>(kGdnNumVHeads / tp) * kGdnHeadDim * kGdnHeadDim * 4ULL) +
            (owns_ple ? (static_cast<size_t>(kHcHiddenSize) * kPleConvStateLen * 2ULL) : 0ULL) +
            (is_last  ? (static_cast<size_t>(kHcHiddenSize) * 2ULL) : 0ULL) +
            kv_blk_b);

        const size_t stage_vram = stage_w + ple_vram + gdn_conv + gdn_ssm + ple_st + qsa_raw +
                                  pc_bytes + arena_bytes + headroom;
        if (stage_vram > max_stage_vram) max_stage_vram = stage_vram;
    }
    return max_stage_vram;
}

size_t Qwen4Arch::extra_arena_bytes(const EngineConfig& cfg, const ModelManifest& /*m*/,
                                    int max_toks, int max_dec_toks) const
{
    const int tp = (cfg.tp_size > 0) ? cfg.tp_size : 1;
    const bool ep_active = cfg.is_ep_active();
    const size_t T      = static_cast<size_t>(std::max(max_toks, 64));
    const size_t TD     = static_cast<size_t>(std::max(max_dec_toks, 64));
    const size_t SH_IL  = static_cast<size_t>(kSharedInterSize / tp);
    const size_t MOE_IL = static_cast<size_t>(ep_active ? kMoeInterSize : (kMoeInterSize / tp));
    const size_t IPR    = static_cast<size_t>(gdn_in_proj_rows(tp));
    const size_t VDL    = static_cast<size_t>(kGdnValDim / tp);
    const size_t QKVR   = static_cast<size_t>(attn_qkv_rows(tp));
    const size_t QHL    = static_cast<size_t>(kAttnNumQHeads / tp);
    const size_t MT     = std::max((T * kTopK + 31) / 32 + kNumExperts,
                                   TD * kTopK + kNumExperts);
    const size_t split_slots = std::max(TD * 16, T);
    const size_t gdn_pf = sybila_gdn_chunkwise_scratch_bytes(max_toks, kGdnNumVHeads / tp);
    const int max_pos   = std::max(cfg.max_seq_len + 256, 32768);

    size_t off = 0;
    auto add = [&](size_t bytes) {
        off = align_up(off, 256);
        off += std::max<size_t>(bytes, 256);
    };

    add(T * kHcHiddenSize * 2);                          // h_a
    add(T * kHcHiddenSize * 2);                          // h_b
    add(T * kHcHiddenSize * 2);                          // h_norm
    add(T * kHcLowrank * 2);                             // hc_d
    add(T * kHcCount * sizeof(float));                   // hc_inj
    add(T * 260 * 2);                                    // hc_down_gemm
    add(T * kHcHiddenSize * 2);                          // hc_up_gemm
    add(T * kHiddenSize * 2);                            // sublayer_in
    add(T * kHiddenSize * 2);                            // sublayer_out
    add(T * kHiddenSize * sizeof(float));                // moe_out_f32
    add(T * 2 * SH_IL * 2);                              // shared_gu_out
    add(T * SH_IL * 2);                                  // shared_inter
    add(T * kHiddenSize * 2);                            // shared_out

    add(T * IPR * 2);                                    // gdn_qkvz_ab
    add(T * VDL * 2);                                    // gdn_core_out
    add(T * VDL * 2);                                    // gdn_norm_out
    add(gdn_pf);                                         // gdn_prefill_scratch

    add(T * QKVR * 2);                                   // attn_qkv
    add(T * QHL * kAttnHeadDim * 2);                     // attn_q
    add(T * QHL * kAttnHeadDim * 2);                     // attn_gate
    add(T * QHL * kAttnHeadDim * 2);                     // attn_out
    add(split_slots * QHL * sizeof(float));              // attn_split_m
    add(split_slots * QHL * sizeof(float));              // attn_split_l
    add(split_slots * QHL * kAttnHeadDim * sizeof(float)); // attn_split_o

    add(T * 640 * 2);                                    // qsa_qk
    add(T * 4 * kQsaIndexerHeadDim * 2);                 // qsa_q_norm
    add(4096ULL * kQsaIndexerHeadDim * 2);               // qsa_k_tile
    add(std::max<size_t>(256ULL * 4 * 2048 * sizeof(float),
                         32ULL * 16 * 512 * 2 * sizeof(float))); // qsa_scores_f32
    add(T * 512 * sizeof(float));                        // qsa_top_val
    add(T * 512 * sizeof(int32_t));                      // qsa_top_idx
    add(T * 2051 * sizeof(int32_t));                     // qsa_topk

    add(T * kPleEmbedDim * 2);                           // ple_emb
    add(T * (kHcHiddenSize + kHiddenSize) * 2);          // ple_kv_proj

    add(T * kTopK * sizeof(int32_t));                    // topk_ids
    add(T * kTopK * sizeof(int32_t));                    // ep_local_topk_ids
    add(T * kTopK * sizeof(float));                      // topk_weights
    add(T * kTopK * MOE_IL * 2);                         // moe_inter
    add(kNumExperts * sizeof(int32_t));                  // moe_exp_cnt
    add((kNumExperts + 1) * sizeof(int32_t));            // moe_exp_off
    add(T * kTopK * sizeof(int32_t));                    // moe_sorted
    add(MT * sizeof(int32_t));                           // moe_tile_exp
    add(MT * sizeof(int32_t));                           // moe_tile_st
    add(MT * sizeof(int32_t));                           // moe_tile_cnt
    add(sizeof(int32_t));                                // moe_num_tiles

    add(T * kHiddenSize * 2);                            // mtp_embed_tmp
    add(T * kHcHiddenSize * 2);                          // mtp_hn_tmp
    add(static_cast<size_t>(max_pos) * kAttnRotaryDim * sizeof(float)); // cos_sin

    return align_up(off, 256);
}

bool Qwen4Arch::verify_checkpoint_manifest(const SafetensorsIndex& ckpt,
                                           const ModelManifest& m) const
{
    bool ok = true;
    const std::string emb_name = ckpt.has("model.language_model.embed_tokens.weight")
        ? "model.language_model.embed_tokens.weight" : "model.embed_tokens.weight";
    ok &= check_tensor_entry(ckpt, emb_name, {m.vocab_size, kHiddenSize});
    ok &= check_tensor_entry(ckpt, "lm_head.weight", {m.vocab_size, kHiddenSize});
    ok &= verify_hc_manifest(ckpt, "model.language_model.hyper_connection_mixer.", false);

    for (int l = 0; l < kNumLayers && ok; ++l) {
        const std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
        ok &= verify_hc_manifest(ckpt, pfx + "attn_hyper_connection.", true);
        ok &= verify_hc_manifest(ckpt, pfx + "mlp_hyper_connection.", true);
        if (is_full_attn_layer(l)) {
            ok &= verify_full_attn_manifest(ckpt, pfx);
        } else {
            ok &= check_tensor_entry(ckpt, pfx + "linear_attn.in_proj_qkv.weight", {8192, kHiddenSize});
            ok &= check_tensor_entry(ckpt, pfx + "linear_attn.in_proj_z.weight",   {4096, kHiddenSize});
            ok &= check_tensor_entry(ckpt, pfx + "linear_attn.in_proj_a.weight",   {kGdnNumVHeads, kHiddenSize});
            ok &= check_tensor_entry(ckpt, pfx + "linear_attn.in_proj_b.weight",   {kGdnNumVHeads, kHiddenSize});
            ok &= check_tensor_entry(ckpt, pfx + "linear_attn.conv1d.weight",      {kGdnConvDim, 1, kGdnConvKernel});
            ok &= check_tensor_entry(ckpt, pfx + "linear_attn.A_log",              {kGdnNumVHeads});
            ok &= check_tensor_entry(ckpt, pfx + "linear_attn.dt_bias",            {kGdnNumVHeads});
            ok &= check_tensor_entry(ckpt, pfx + "linear_attn.norm.weight",        {kGdnHeadDim});
            ok &= check_tensor_entry(ckpt, pfx + "linear_attn.out_proj.weight",    {kHiddenSize, kGdnValDim});
        }
        ok &= verify_moe_manifest(ckpt, pfx);
    }

    if (ok) {
        const std::string ple_pfx = "model.language_model.layers." + std::to_string(kPleLayerIdx) + ".ple.";
        for (int s = 0; s < kPleNumShards && ok; ++s) {
            const std::string sn = ple_pfx + "ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
            ok &= check_tensor_entry(ckpt, sn, {kPleRowsPerShard, kPleHeadDim}, DType::kFP8_E4M3FN);
        }
        if (!ckpt.has(ple_pfx + "ple_embedding.ngram_embedding.weight_scale") &&
            !ckpt.has(ple_pfx + "ple_embedding.weight_scale")) {
            std::fprintf(stderr, "[sybila][qwen4] MANIFEST FAIL: Missing PLE weight_scale\n");
            ok = false;
        }
        ok &= check_tensor_entry(ckpt, ple_pfx + "ple_embedding.layer_multipliers", {kPleNgramSize}, DType::kI64);
        ok &= check_tensor_entry(ckpt, ple_pfx + "ple_embedding.ngram_heads_vocab_sizes", {kPleNumHeads}, DType::kI64);
        ok &= check_tensor_entry(ckpt, ple_pfx + "ple_embedding.ngram_heads_offsets", {kPleNumHeads}, DType::kI64);
        ok &= check_tensor_entry(ckpt, ple_pfx + "key_proj.weight",   {kHcHiddenSize, kPleEmbedDim});
        ok &= check_tensor_entry(ckpt, ple_pfx + "value_proj.weight", {kHiddenSize, kPleEmbedDim});
        ok &= check_tensor_entry(ckpt, ple_pfx + "norm_key.weight",   {kHcHiddenSize});
        ok &= check_tensor_entry(ckpt, ple_pfx + "norm_query.weight", {kHcHiddenSize});
        ok &= check_tensor_entry(ckpt, ple_pfx + "norm_conv.weight",  {kHcHiddenSize});
        ok &= check_tensor_entry(ckpt, ple_pfx + "conv1d.weight",     {kHcHiddenSize, 1, kPleConvKernel});
    }

    if (ok && ckpt.has("mtp.fc_embedding.weight")) {
        ok &= check_tensor_entry(ckpt, "mtp.pre_fc_norm_embedding.weight", {kHiddenSize});
        ok &= check_tensor_entry(ckpt, "mtp.pre_fc_norm_hidden.weight",    {kHcHiddenSize});
        ok &= check_tensor_entry(ckpt, "mtp.fc_embedding.weight",          {kHiddenSize, kHiddenSize});
        ok &= check_tensor_entry(ckpt, "mtp.fc_hidden.weight",             {kHiddenSize, kHiddenSize});
        ok &= verify_hc_manifest(ckpt, "mtp.layers.0.attn_hyper_connection.", true);
        ok &= verify_hc_manifest(ckpt, "mtp.layers.0.mlp_hyper_connection.", true);
        ok &= verify_full_attn_manifest(ckpt, "mtp.layers.0.");
        ok &= verify_moe_manifest(ckpt, "mtp.layers.0.");
        ok &= verify_hc_manifest(ckpt, "mtp.hyper_connection_mixer.", false);
    }

    return ok;
}

// ============================================================================
// Scratch Arena Carve + RoPE Table Precomputation
// ============================================================================

void Qwen4Arch::ensure_arch_scratch(GpuContext& ctx, int rank) {
    auto& ar = arch_arena_[rank];
    if (ar.carved) return;

    const auto& ca = ctx.arena[rank];
    const int tp   = ctx.tp_size;
    const bool ep_active = ctx.cfg.is_ep_active();
    const size_t T      = static_cast<size_t>(std::max(ca.max_toks, 64));
    const size_t TD     = static_cast<size_t>(std::max(ca.max_dec_toks, 64));
    const size_t SH_IL  = static_cast<size_t>(kSharedInterSize / tp);
    const size_t MOE_IL = static_cast<size_t>(ep_active ? kMoeInterSize : (kMoeInterSize / tp));
    const size_t IPR    = static_cast<size_t>(gdn_in_proj_rows(tp));
    const size_t VDL    = static_cast<size_t>(kGdnValDim / tp);
    const size_t QKVR   = static_cast<size_t>(attn_qkv_rows(tp));
    const size_t QHL    = static_cast<size_t>(kAttnNumQHeads / tp);
    const size_t MT     = std::max((T * kTopK + 31) / 32 + kNumExperts,
                                   TD * kTopK + kNumExperts);
    const size_t split_slots = std::max(TD * 16, T);
    const size_t gdn_pf      = sybila_gdn_chunkwise_scratch_bytes(ca.max_toks, kGdnNumVHeads / tp);
    const int max_pos        = std::max(ctx.cfg.max_seq_len + 256, 32768);

    uint8_t* base = static_cast<uint8_t*>(ca.arch_scratch);
    size_t offset = 0;
    auto carve = [&](auto*& ptr, size_t bytes) {
        offset = align_up(offset, 256);
        using PtrT = std::remove_reference_t<decltype(ptr)>;
        ptr = reinterpret_cast<PtrT>(base + offset);
        offset += std::max<size_t>(bytes, 256);
    };

    carve(ar.h_a,                 T * kHcHiddenSize * 2);
    carve(ar.h_b,                 T * kHcHiddenSize * 2);
    carve(ar.h_norm,              T * kHcHiddenSize * 2);
    carve(ar.hc_d,                T * kHcLowrank * 2);
    carve(ar.hc_inj,              T * kHcCount * sizeof(float));
    carve(ar.hc_down_gemm,        T * 260 * 2);
    carve(ar.hc_up_gemm,          T * kHcHiddenSize * 2);
    carve(ar.sublayer_in,         T * kHiddenSize * 2);
    carve(ar.sublayer_out,        T * kHiddenSize * 2);
    carve(ar.moe_out_f32,         T * kHiddenSize * sizeof(float));
    carve(ar.shared_gu_out,       T * 2 * SH_IL * 2);
    carve(ar.shared_inter,        T * SH_IL * 2);
    carve(ar.shared_out,          T * kHiddenSize * 2);

    carve(ar.gdn_qkvz_ab,         T * IPR * 2);
    carve(ar.gdn_core_out,        T * VDL * 2);
    carve(ar.gdn_norm_out,        T * VDL * 2);
    carve(ar.gdn_prefill_scratch, gdn_pf);

    carve(ar.attn_qkv,            T * QKVR * 2);
    carve(ar.attn_q,              T * QHL * kAttnHeadDim * 2);
    carve(ar.attn_gate,           T * QHL * kAttnHeadDim * 2);
    carve(ar.attn_out,            T * QHL * kAttnHeadDim * 2);
    carve(ar.attn_split_m,        split_slots * QHL * sizeof(float));
    carve(ar.attn_split_l,        split_slots * QHL * sizeof(float));
    carve(ar.attn_split_o,        split_slots * QHL * kAttnHeadDim * sizeof(float));

    carve(ar.qsa_qk,              T * 640 * 2);
    carve(ar.qsa_q_norm,          T * 4 * kQsaIndexerHeadDim * 2);
    carve(ar.qsa_k_tile,          4096ULL * kQsaIndexerHeadDim * 2);
    carve(ar.qsa_scores_f32,      std::max<size_t>(256ULL * 4 * 2048 * sizeof(float),
                                                   32ULL * 16 * 512 * 2 * sizeof(float)));
    carve(ar.qsa_top_val,         T * 512 * sizeof(float));
    carve(ar.qsa_top_idx,         T * 512 * sizeof(int32_t));
    carve(ar.qsa_topk,            T * 2051 * sizeof(int32_t));

    carve(ar.ple_emb,             T * kPleEmbedDim * 2);
    carve(ar.ple_kv_proj,         T * (kHcHiddenSize + kHiddenSize) * 2);

    carve(ar.topk_ids,            T * kTopK * sizeof(int32_t));
    carve(ar.ep_local_topk_ids,   T * kTopK * sizeof(int32_t));
    carve(ar.topk_weights,        T * kTopK * sizeof(float));
    carve(ar.moe_inter,           T * kTopK * MOE_IL * 2);
    carve(ar.moe_exp_cnt,         kNumExperts * sizeof(int32_t));
    carve(ar.moe_exp_off,         (kNumExperts + 1) * sizeof(int32_t));
    carve(ar.moe_sorted,          T * kTopK * sizeof(int32_t));
    carve(ar.moe_tile_exp,        MT * sizeof(int32_t));
    carve(ar.moe_tile_st,         MT * sizeof(int32_t));
    carve(ar.moe_tile_cnt,        MT * sizeof(int32_t));
    carve(ar.moe_num_tiles,       sizeof(int32_t));

    carve(ar.mtp_embed_tmp,       T * kHiddenSize * 2);
    carve(ar.mtp_hn_tmp,          T * kHcHiddenSize * 2);
    carve(ar.cos_sin,             static_cast<size_t>(max_pos) * kAttnRotaryDim * sizeof(float));

    ar.max_pos = max_pos;
    ar.carved  = true;
    final_h_ptr_[rank] = ca.mtp_saved_target_h;
}

// ============================================================================
// Weight Loader (Parallel TP+EP Upload + NUMA-Pinned Host-Mapped PLE)
// ============================================================================

void Qwen4Arch::rebuild_ple_ptrs(GpuContext& ctx) {
    const int tp = tp_size_;
    const int pp = pp_size_;
    const auto& cfg = ctx.cfg;
    if (!cfg.load_ple || tp <= 0) return;
    const int64_t ple_rows_r = kPleTotalRows / tp;
    for (int r = 0; r < total_ranks_; ++r) {
        const int stage = ctx.stage_of(r);
        const StageLayerRange range = layer_range_for_stage(kNumLayers, pp, stage);
        if (range.contains(kPleLayerIdx) && weights_[r].ple.loaded) {
            auto& pt = ple_ptrs_[r];
            std::memset(&pt, 0, sizeof(pt));
            pt.tp_size       = tp;
            pt.rows_per_rank = ple_rows_r;
            pt.weight_scale  = host_ple_scale_;
            pt.multipliers   = weights_[r].ple.multipliers;
            pt.vocab_sizes   = weights_[r].ple.vocab_sizes;
            pt.offsets       = weights_[r].ple.offsets;
            if (cfg.ple_on_host) (void)hipSetDevice(cfg.device_ids[static_cast<size_t>(r)]);
            for (int k = 0; k < tp; ++k) {
                const int peer = ctx.global_rank(stage, k);
                if (cfg.ple_on_host && weights_[peer].ple.ngram_fp8_host != nullptr) {
                    void* dptr = nullptr;
                    if (hipHostGetDevicePointer(&dptr, weights_[peer].ple.ngram_fp8_host, 0) == hipSuccess && dptr) {
                        pt.rank_fp8[k] = static_cast<const uint8_t*>(dptr);
                    } else {
                        (void)hipGetLastError();
                        pt.rank_fp8[k] = weights_[peer].ple.ngram_fp8;
                    }
                } else {
                    pt.rank_fp8[k] = weights_[peer].ple.ngram_fp8;
                }
            }
        }
    }
}

bool Qwen4Arch::load_weights(GpuContext& ctx, SafetensorsIndex& ckpt) {
    const auto t0 = std::chrono::steady_clock::now();
    tp_size_     = ctx.tp_size;
    pp_size_     = std::max(ctx.pp_size, 1);
    total_ranks_ = ctx.total_ranks;
    const int tp = tp_size_;
    const int pp = pp_size_;
    const auto& cfg = ctx.cfg;
    const auto& m   = ctx.manifest;

    if (cfg.ep_size != 1 && cfg.ep_size != tp) {
        std::fprintf(stderr, "[sybila][qwen4] ERROR: ep_size=%d must be 1 or equal to tp_size=%d\n",
                     cfg.ep_size, tp);
        return false;
    }
    if (cfg.is_ep_active() && (kNumExperts % cfg.ep_size != 0)) {
        std::fprintf(stderr, "[sybila][qwen4] ERROR: ep_size=%d does not evenly divide kNumExperts=%d\n",
                     cfg.ep_size, kNumExperts);
        return false;
    }
    ep_size_ = cfg.is_ep_active() ? cfg.ep_size : 1;
    const bool ep_active = (ep_size_ > 1);

    const bool do_ple = cfg.load_ple;
    const bool do_mtp = cfg.load_spec && ckpt.has("mtp.fc_embedding.weight");

    const size_t vocab_l        = static_cast<size_t>(cfg.vocab_local(m));
    const size_t shared_inter_l = static_cast<size_t>(kSharedInterSize / tp);
    const size_t routed_inter_l = static_cast<size_t>(ep_active ? kMoeInterSize : (kMoeInterSize / tp));
    const size_t routed_n_sc_l  = static_cast<size_t>(moe_scale_n_blocks(static_cast<int>(routed_inter_l)));
    const size_t kd_l           = static_cast<size_t>(kGdnKeyDim / tp);
    const size_t vd_l           = static_cast<size_t>(kGdnValDim / tp);
    const size_t vh_l           = static_cast<size_t>(kGdnNumVHeads / tp);
    const size_t gdn_ipr        = static_cast<size_t>(gdn_in_proj_rows(tp));
    const size_t qh_l           = static_cast<size_t>(kAttnNumQHeads / tp);
    const size_t kvh_l          = static_cast<size_t>(attn_kv_heads_local(tp));
    const size_t qkv_r          = static_cast<size_t>(attn_qkv_rows(tp));
    const int64_t ple_rows_r    = kPleTotalRows / tp;

    std::mutex ple_reg_mu;
    std::atomic<bool> alloc_ok{true};

    auto alloc_w = [&](int rank, auto*& field, size_t bytes, bool zero, const char* tag) -> bool {
        using PtrT = std::remove_reference_t<decltype(field)>;
        void* p = gpu_alloc(bytes, zero, rank, tag);
        field = static_cast<PtrT>(p);
        if (!p) return false;
        weight_slots_[rank].push_back(TrackedWeightBuf::make(field, bytes));
        return true;
    };

    auto alloc_hc = [&](HcWeights& hc, int rank) -> bool {
        return alloc_w(rank, hc.hc_norm, kHcHiddenSize * 2, false, "hc_norm") &&
               alloc_w(rank, hc.down_inj_w, 272ULL * kHcHiddenSize * 2, true, "hc_down_inj") &&
               alloc_w(rank, hc.up_w, static_cast<size_t>(kHcHiddenSize) * kHcLowrank * 2, false, "hc_up");
    };

    auto alloc_fa = [&](FullAttnWeights& fa, int rank) -> bool {
        return alloc_w(rank, fa.qkv_proj, qkv_r * kHiddenSize * 2, false, "fa_qkv") &&
               alloc_w(rank, fa.q_norm, kAttnHeadDim * 2, false, "fa_qnorm") &&
               alloc_w(rank, fa.k_norm, kAttnHeadDim * 2, false, "fa_knorm") &&
               alloc_w(rank, fa.o_proj, static_cast<size_t>(kHiddenSize) * qh_l * kAttnHeadDim * 2, false, "fa_o") &&
               alloc_w(rank, fa.idx_qk_proj, 640ULL * kHiddenSize * 2, false, "fa_idx_qk") &&
               alloc_w(rank, fa.idx_q_norm, kQsaIndexerHeadDim * 2, false, "fa_idx_qn") &&
               alloc_w(rank, fa.idx_k_norm, kQsaIndexerHeadDim * 2, false, "fa_idx_kn");
    };

    auto alloc_la = [&](LinearAttnWeights& la, int rank) -> bool {
        return alloc_w(rank, la.in_proj_qkvz_ab, gdn_ipr * kHiddenSize * 2, true, "gdn_in") &&
               alloc_w(rank, la.conv1d_w, (2 * kd_l + vd_l) * kGdnConvKernel * 2, false, "gdn_conv") &&
               alloc_w(rank, la.neg_exp_A, vh_l * sizeof(float), false, "gdn_A") &&
               alloc_w(rank, la.dt_bias, vh_l * sizeof(float), false, "gdn_dt") &&
               alloc_w(rank, la.norm_w, kGdnHeadDim * 2, false, "gdn_norm") &&
               alloc_w(rank, la.out_proj, static_cast<size_t>(kHiddenSize) * vd_l * 2, false, "gdn_out");
    };

    auto alloc_moe = [&](MoeWeights& mw, int rank) -> bool {
        const ExpertRange er = ep_expert_range(kNumExperts, ep_size_, ctx.tp_rank_of(rank));
        const size_t local_e = static_cast<size_t>(er.count);
        return alloc_w(rank, mw.gate_w, static_cast<size_t>(kNumExperts) * kHiddenSize * 2, false, "moe_gate") &&
               alloc_w(rank, mw.w13_fp8, local_e * 2 * routed_inter_l * kHiddenSize, false, "moe_w13") &&
               alloc_w(rank, mw.s13_f32, local_e * 2 * routed_n_sc_l * 16 * sizeof(float), false, "moe_s13") &&
               alloc_w(rank, mw.w2_fp8, local_e * kHiddenSize * routed_inter_l, false, "moe_w2") &&
               alloc_w(rank, mw.s2_f32, local_e * 16 * routed_n_sc_l * sizeof(float), false, "moe_s2") &&
               alloc_w(rank, mw.shared_gu, 2 * shared_inter_l * kHiddenSize * 2, false, "sh_gu") &&
               alloc_w(rank, mw.shared_dn, static_cast<size_t>(kHiddenSize) * shared_inter_l * 2, false, "sh_dn") &&
               alloc_w(rank, mw.shared_gate, kHiddenSize * 2, false, "sh_gate");
    };

    auto alloc_ple_shard = [&](PleWeights& p, size_t bytes, int rank, int dev_id) -> bool {
        if (!cfg.ple_on_host) {
            p.ngram_fp8_bytes = bytes;
            return alloc_w(rank, p.ngram_fp8, bytes, false, "ple_fp8");
        }
        constexpr size_t kHuge = 2ULL * 1024ULL * 1024ULL;
        const size_t abytes = align_up(bytes, kHuge);
#ifdef __linux__
        void* mp = ::mmap(nullptr, abytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mp != MAP_FAILED) {
            (void)::madvise(mp, abytes, MADV_HUGEPAGE);
            static constexpr int kGpuNuma[8] = {3, 3, 2, 2, 1, 1, 0, 0};
            int numa = (dev_id >= 0 && dev_id < 8) ? kGpuNuma[dev_id] : 0;
            if (numa == 2) numa = 1; // AS-4124GQ-TNMI node 2 has 0 MB RAM
#ifdef SYS_mbind
            unsigned long mask = 1UL << static_cast<unsigned>(numa);
            (void)::syscall(SYS_mbind, mp, abytes, MPOL_PREFERRED, &mask, 64UL, 0U);
#endif
            auto* bp = static_cast<volatile uint8_t*>(mp);
            for (size_t off = 0; off < abytes; off += kHuge) bp[off] = 0;

            void* dptr = nullptr;
            hipError_t e1 = hipErrorUnknown, e2 = hipErrorUnknown;
            {
                std::lock_guard<std::mutex> lk(ple_reg_mu);
                e1 = hipHostRegister(mp, abytes, hipHostRegisterPortable | hipHostRegisterMapped);
                if (e1 == hipSuccess) {
                    e2 = hipHostGetDevicePointer(&dptr, mp, 0);
                    if (e2 != hipSuccess || !dptr) {
                        (void)hipGetLastError();
                        (void)hipHostUnregister(mp);
                        dptr = nullptr;
                    }
                } else {
                    (void)hipGetLastError();
                }
            }
            if (e1 == hipSuccess && e2 == hipSuccess && dptr) {
                p.ngram_fp8       = static_cast<uint8_t*>(dptr);
                p.ngram_fp8_host  = static_cast<uint8_t*>(mp);
                p.ngram_fp8_bytes = abytes;
                p.ngram_fp8_mmap  = true;
                return true;
            }
            (void)::munmap(mp, abytes);
        }
#endif
        void* hp = nullptr;
        void* dptr = nullptr;
        hipError_t e1 = hipErrorUnknown, e2 = hipErrorUnknown;
        {
            std::lock_guard<std::mutex> lk(ple_reg_mu);
            e1 = hipHostMalloc(&hp, abytes, hipHostMallocMapped | hipHostMallocPortable);
            if (e1 == hipSuccess && hp) {
                e2 = hipHostGetDevicePointer(&dptr, hp, 0);
                if (e2 != hipSuccess || !dptr) {
                    (void)hipGetLastError();
                    (void)hipHostFree(hp);
                    hp = nullptr;
                    dptr = nullptr;
                }
            } else {
                (void)hipGetLastError();
            }
        }
        if (e1 == hipSuccess && e2 == hipSuccess && hp && dptr) {
            p.ngram_fp8       = static_cast<uint8_t*>(dptr);
            p.ngram_fp8_host  = static_cast<uint8_t*>(hp);
            p.ngram_fp8_bytes = abytes;
            p.ngram_fp8_mmap  = false;
            return true;
        }
        return false;
    };

    // 1. Allocate GPU weight tensors on all PP x TP ranks in parallel (stage-sliced!)
    ctx.parallel_for_ranks([&](int rank) {
        const int dev       = cfg.device_ids[static_cast<size_t>(rank)];
        const int stage     = ctx.stage_of(rank);
        const bool is_first = ctx.is_first_stage(rank);
        const bool is_last  = ctx.is_last_stage(rank);
        const StageLayerRange range = layer_range_for_stage(kNumLayers, pp, stage);
        const bool owns_ple = range.contains(kPleLayerIdx);

        weight_slots_[rank].clear();
        std::vector<uint8_t>().swap(host_weight_slab_[rank]);

        bool ok = (hipSetDevice(dev) == hipSuccess);
        auto& rw = weights_[rank];
        if (ok && (is_first || (is_last && do_mtp))) {
            ok = alloc_w(rank, rw.embed_tokens, static_cast<size_t>(m.vocab_size) * kHiddenSize * 2, false, "embed");
        }
        if (ok && is_last) {
            ok = alloc_w(rank, rw.lm_head, vocab_l * kHiddenSize * 2, false, "lm_head") &&
                 alloc_hc(rw.hc_mixer, rank);
        }
        for (int l = range.start; l < range.end && ok; ++l) {
            auto& lw = rw.layers[l];
            lw.is_full_attn = is_full_attn_layer(l);
            ok = alloc_hc(lw.attn_hc, rank) && alloc_hc(lw.mlp_hc, rank);
            if (ok) ok = lw.is_full_attn ? alloc_fa(lw.full_attn, rank) : alloc_la(lw.linear_attn, rank);
            if (ok) ok = alloc_moe(lw.moe, rank);
        }
        if (ok && do_ple && owns_ple) {
            auto& p = rw.ple;
            ok = alloc_ple_shard(p, static_cast<size_t>(ple_rows_r) * kPleHeadDim, rank, dev);
            if (ok) {
                ok = alloc_w(rank, p.multipliers, kPleNgramSize * sizeof(int64_t), false, "ple_mult") &&
                     alloc_w(rank, p.vocab_sizes, kPleNumHeads * sizeof(int64_t), false, "ple_vs") &&
                     alloc_w(rank, p.offsets, kPleNumHeads * sizeof(int64_t), false, "ple_off") &&
                     alloc_w(rank, p.key_val_proj, static_cast<size_t>(kHcHiddenSize + kHiddenSize) * kPleEmbedDim * 2, false, "ple_kvp") &&
                     alloc_w(rank, p.norm_key, kHcHiddenSize * 2, false, "ple_nk") &&
                     alloc_w(rank, p.norm_query, kHcHiddenSize * 2, false, "ple_nq") &&
                     alloc_w(rank, p.norm_conv, kHcHiddenSize * 2, false, "ple_nc") &&
                     alloc_w(rank, p.conv1d_w, kHcHiddenSize * kPleConvKernel * 2, false, "ple_conv");
            }
        }
        if (ok && do_mtp && is_last) {
            auto& mtp = rw.mtp;
            ok = alloc_w(rank, mtp.pre_fc_norm_embed, kHiddenSize * 2, false, "mtp_ne") &&
                 alloc_w(rank, mtp.pre_fc_norm_hidden, kHcHiddenSize * 2, false, "mtp_nh") &&
                 alloc_w(rank, mtp.fc_embed, static_cast<size_t>(kHiddenSize) * kHiddenSize * 2, false, "mtp_fce") &&
                 alloc_w(rank, mtp.fc_hidden, static_cast<size_t>(kHiddenSize) * kHiddenSize * 2, false, "mtp_fch") &&
                 alloc_hc(mtp.attn_hc, rank) && alloc_hc(mtp.mlp_hc, rank) &&
                 alloc_fa(mtp.full_attn, rank) && alloc_moe(mtp.moe, rank) &&
                 alloc_hc(mtp.hc_mixer, rank);
        }
        if (!ok) alloc_ok.store(false, std::memory_order_release);
    });

    if (!alloc_ok.load()) {
        free_weights(ctx);
        return false;
    }

    // 2. Parallel per-rank streaming read & upload via thread-safe SafetensorsIndex::read_slice
    std::atomic<bool> load_ok{true};

    ctx.parallel_for_ranks([&](int rank) {
        const int dev       = cfg.device_ids[static_cast<size_t>(rank)];
        const int stage     = ctx.stage_of(rank);
        const int tp_rank   = ctx.tp_rank_of(rank);
        const bool is_first = ctx.is_first_stage(rank);
        const bool is_last  = ctx.is_last_stage(rank);
        const StageLayerRange range = layer_range_for_stage(kNumLayers, pp, stage);
        const bool owns_ple = range.contains(kPleLayerIdx);

        (void)hipSetDevice(dev);
        hipStream_t st = ctx.main_streams[rank];
        auto& rw = weights_[rank];

        std::vector<uint8_t>  raw_buf;
        std::vector<uint16_t> bf16_buf;
        std::vector<float>    f32_buf;

        auto load_bf16_rep = [&](const std::string& name, void* dst, size_t dst_off_bytes, size_t elems) -> bool {
            const SafetensorEntry* e = ckpt.find(name);
            if (!e || !ckpt.read_tensor_host(name, raw_buf)) return false;
            void* d = static_cast<uint8_t*>(dst) + dst_off_bytes;
            if (e->dtype == DType::kBF16) {
                return hipMemcpyAsync(d, raw_buf.data(), elems * 2, hipMemcpyHostToDevice, st) == hipSuccess &&
                       hipStreamSynchronize(st) == hipSuccess;
            }
            bf16_buf.resize(elems);
            convert_to_bf16_cpu(raw_buf.data(), e->dtype, bf16_buf.data(), elems);
            return hipMemcpyAsync(d, bf16_buf.data(), elems * 2, hipMemcpyHostToDevice, st) == hipSuccess &&
                   hipStreamSynchronize(st) == hipSuccess;
        };

        auto load_bf16_row_shard = [&](const std::string& name, void* dst, size_t dst_off_bytes,
                                       size_t rows_l, size_t cols, size_t row_start) -> bool {
            const SafetensorEntry* e = ckpt.find(name);
            if (!e) return false;
            const size_t eb = dtype_elem_bytes(e->dtype);
            const size_t nbytes = rows_l * cols * eb;
            raw_buf.resize(nbytes);
            if (!ckpt.read_slice(name, row_start * cols * eb, nbytes, raw_buf.data())) return false;
            void* d = static_cast<uint8_t*>(dst) + dst_off_bytes;
            if (e->dtype == DType::kBF16) {
                return hipMemcpyAsync(d, raw_buf.data(), rows_l * cols * 2, hipMemcpyHostToDevice, st) == hipSuccess &&
                       hipStreamSynchronize(st) == hipSuccess;
            }
            bf16_buf.resize(rows_l * cols);
            convert_to_bf16_cpu(raw_buf.data(), e->dtype, bf16_buf.data(), rows_l * cols);
            return hipMemcpyAsync(d, bf16_buf.data(), rows_l * cols * 2, hipMemcpyHostToDevice, st) == hipSuccess &&
                   hipStreamSynchronize(st) == hipSuccess;
        };

        auto load_bf16_col_shard = [&](const std::string& name, void* dst,
                                       size_t num_rows, size_t src_cols,
                                       size_t col_start, size_t dst_cols) -> bool {
            const SafetensorEntry* e = ckpt.find(name);
            if (!e || !ckpt.read_tensor_host(name, raw_buf)) return false;
            const size_t eb = dtype_elem_bytes(e->dtype);
            bf16_buf.resize(num_rows * dst_cols);
            for (size_t r = 0; r < num_rows; ++r) {
                const uint8_t* srow = raw_buf.data() + (r * src_cols + col_start) * eb;
                convert_to_bf16_cpu(srow, e->dtype, bf16_buf.data() + r * dst_cols, dst_cols);
            }
            return hipMemcpyAsync(dst, bf16_buf.data(), num_rows * dst_cols * 2, hipMemcpyHostToDevice, st) == hipSuccess &&
                   hipStreamSynchronize(st) == hipSuccess;
        };

        auto load_hc = [&](const std::string& pfx, bool has_inj, HcWeights& hc) -> bool {
            bool ok = true;
            ok &= load_bf16_rep(pfx + "hc_norm.weight", hc.hc_norm, 0, kHcHiddenSize);
            ok &= load_bf16_rep(pfx + "input_mix_weight_down.weight", hc.down_inj_w, 0,
                                static_cast<size_t>(kHcLowrank) * kHcHiddenSize);
            if (has_inj) {
                ok &= load_bf16_rep(pfx + "block_inject_weight.weight", hc.down_inj_w,
                                    static_cast<size_t>(kHcLowrank) * kHcHiddenSize * 2,
                                    static_cast<size_t>(kHcCount) * kHcHiddenSize);
            }
            ok &= load_bf16_rep(pfx + "input_mix_weight_up.weight", hc.up_w, 0,
                                static_cast<size_t>(kHcHiddenSize) * kHcLowrank);
            return ok;
        };

        auto load_fa = [&](const std::string& pfx, FullAttnWeights& fa) -> bool {
            const size_t q_rows  = qh_l * (2 * kAttnHeadDim);
            const size_t kv_rows = kvh_l * kAttnHeadDim;
            const size_t kv_r0   = static_cast<size_t>(attn_kv_head_id(tp_rank, tp)) * kAttnHeadDim;
            bool ok = true;
            ok &= load_bf16_row_shard(pfx + "self_attn.q_proj.weight", fa.qkv_proj, 0,
                                      q_rows, kHiddenSize, static_cast<size_t>(tp_rank) * q_rows);
            ok &= load_bf16_row_shard(pfx + "self_attn.k_proj.weight", fa.qkv_proj,
                                      q_rows * kHiddenSize * 2, kv_rows, kHiddenSize, kv_r0);
            ok &= load_bf16_row_shard(pfx + "self_attn.v_proj.weight", fa.qkv_proj,
                                      (q_rows + kv_rows) * kHiddenSize * 2, kv_rows, kHiddenSize, kv_r0);
            ok &= load_bf16_rep(pfx + "self_attn.q_norm.weight", fa.q_norm, 0, kAttnHeadDim);
            ok &= load_bf16_rep(pfx + "self_attn.k_norm.weight", fa.k_norm, 0, kAttnHeadDim);
            ok &= load_bf16_col_shard(pfx + "self_attn.o_proj.weight", fa.o_proj,
                                      kHiddenSize, 4096, static_cast<size_t>(tp_rank) * qh_l * kAttnHeadDim,
                                      qh_l * kAttnHeadDim);
            ok &= load_bf16_rep(pfx + "self_attn.indexer.index_qk_proj.weight",
                                fa.idx_qk_proj, 0, 640ULL * kHiddenSize);
            ok &= load_bf16_rep(pfx + "self_attn.indexer.q_layernorm.weight",
                                fa.idx_q_norm, 0, kQsaIndexerHeadDim);
            ok &= load_bf16_rep(pfx + "self_attn.indexer.k_layernorm.weight",
                                fa.idx_k_norm, 0, kQsaIndexerHeadDim);
            return ok;
        };

        auto load_la = [&](const std::string& pfx, LinearAttnWeights& la) -> bool {
            const size_t z_off = 2 * kd_l + vd_l;
            const size_t a_off = 2 * kd_l + 2 * vd_l;
            const size_t b_off = a_off + vh_l;
            bool ok = true;

            // in_proj_qkv: [8192, 2048] = Q[0..2047], K[2048..4095], V[4096..8191]
            ok &= load_bf16_row_shard(pfx + "linear_attn.in_proj_qkv.weight", la.in_proj_qkvz_ab,
                                      0, kd_l, kHiddenSize, static_cast<size_t>(tp_rank) * kd_l);
            ok &= load_bf16_row_shard(pfx + "linear_attn.in_proj_qkv.weight", la.in_proj_qkvz_ab,
                                      kd_l * kHiddenSize * 2, kd_l, kHiddenSize,
                                      static_cast<size_t>(kGdnKeyDim) + static_cast<size_t>(tp_rank) * kd_l);
            ok &= load_bf16_row_shard(pfx + "linear_attn.in_proj_qkv.weight", la.in_proj_qkvz_ab,
                                      2 * kd_l * kHiddenSize * 2, vd_l, kHiddenSize,
                                      static_cast<size_t>(2 * kGdnKeyDim) + static_cast<size_t>(tp_rank) * vd_l);
            ok &= load_bf16_row_shard(pfx + "linear_attn.in_proj_z.weight", la.in_proj_qkvz_ab,
                                      z_off * kHiddenSize * 2, vd_l, kHiddenSize,
                                      static_cast<size_t>(tp_rank) * vd_l);
            ok &= load_bf16_row_shard(pfx + "linear_attn.in_proj_a.weight", la.in_proj_qkvz_ab,
                                      a_off * kHiddenSize * 2, vh_l, kHiddenSize,
                                      static_cast<size_t>(tp_rank) * vh_l);
            ok &= load_bf16_row_shard(pfx + "linear_attn.in_proj_b.weight", la.in_proj_qkvz_ab,
                                      b_off * kHiddenSize * 2, vh_l, kHiddenSize,
                                      static_cast<size_t>(tp_rank) * vh_l);

            // conv1d.weight: [8192, 1, 4] matching [Q, K, V]
            ok &= load_bf16_row_shard(pfx + "linear_attn.conv1d.weight", la.conv1d_w,
                                      0, kd_l, kGdnConvKernel, static_cast<size_t>(tp_rank) * kd_l);
            ok &= load_bf16_row_shard(pfx + "linear_attn.conv1d.weight", la.conv1d_w,
                                      kd_l * kGdnConvKernel * 2, kd_l, kGdnConvKernel,
                                      static_cast<size_t>(kGdnKeyDim) + static_cast<size_t>(tp_rank) * kd_l);
            ok &= load_bf16_row_shard(pfx + "linear_attn.conv1d.weight", la.conv1d_w,
                                      2 * kd_l * kGdnConvKernel * 2, vd_l, kGdnConvKernel,
                                      static_cast<size_t>(2 * kGdnKeyDim) + static_cast<size_t>(tp_rank) * vd_l);

            // A_log -> -exp(A_log) FP32
            if (ok) {
                const SafetensorEntry* ae = ckpt.find(pfx + "linear_attn.A_log");
                ok = (ae != nullptr) && ckpt.read_tensor_host(pfx + "linear_attn.A_log", raw_buf);
                if (ok) {
                    f32_buf.resize(kGdnNumVHeads);
                    convert_to_f32_cpu(raw_buf.data(), ae->dtype, f32_buf.data(), kGdnNumVHeads);
                    for (size_t i = 0; i < vh_l; ++i) {
                        f32_buf[i] = -std::exp(f32_buf[static_cast<size_t>(tp_rank) * vh_l + i]);
                    }
                    ok = (hipMemcpyAsync(la.neg_exp_A, f32_buf.data(), vh_l * sizeof(float),
                                         hipMemcpyHostToDevice, st) == hipSuccess) &&
                         (hipStreamSynchronize(st) == hipSuccess);
                }
            }
            if (ok) {
                const SafetensorEntry* de = ckpt.find(pfx + "linear_attn.dt_bias");
                ok = (de != nullptr) && ckpt.read_tensor_host(pfx + "linear_attn.dt_bias", raw_buf);
                if (ok) {
                    f32_buf.resize(kGdnNumVHeads);
                    convert_to_f32_cpu(raw_buf.data(), de->dtype, f32_buf.data(), kGdnNumVHeads);
                    ok = (hipMemcpyAsync(la.dt_bias, f32_buf.data() + static_cast<size_t>(tp_rank) * vh_l,
                                         vh_l * sizeof(float), hipMemcpyHostToDevice, st) == hipSuccess) &&
                         (hipStreamSynchronize(st) == hipSuccess);
                }
            }
            ok &= load_bf16_rep(pfx + "linear_attn.norm.weight", la.norm_w, 0, kGdnHeadDim);
            ok &= load_bf16_col_shard(pfx + "linear_attn.out_proj.weight", la.out_proj,
                                      kHiddenSize, kGdnValDim, static_cast<size_t>(tp_rank) * vd_l, vd_l);
            return ok;
        };

        auto load_moe = [&](const std::string& pfx, MoeWeights& mw) -> bool {
            bool ok = load_bf16_rep(pfx + "mlp.gate.weight", mw.gate_w, 0,
                                    static_cast<size_t>(kNumExperts) * kHiddenSize);
            const ExpertRange er = ep_expert_range(kNumExperts, ep_size_, tp_rank);
            const int local_e = er.count;
            const size_t r_col0  = ep_active ? 0ULL : (static_cast<size_t>(tp_rank) * routed_inter_l);
            const size_t r_sc_r0 = r_col0 / kFp8BlockSize;
            const size_t sh_col0 = static_cast<size_t>(tp_rank) * shared_inter_l;

            // Pack all local experts into contiguous host buffers then single H2D copy per tensor!
            std::vector<uint8_t> h_w13(static_cast<size_t>(local_e) * 2 * routed_inter_l * kHiddenSize);
            std::vector<float>   h_s13(static_cast<size_t>(local_e) * 2 * routed_n_sc_l * 16);
            std::vector<uint8_t> h_w2(static_cast<size_t>(local_e) * kHiddenSize * routed_inter_l);
            std::vector<float>   h_s2(static_cast<size_t>(local_e) * 16 * routed_n_sc_l);

            for (int le = 0; le < local_e && ok; ++le) {
                const int e = er.start + le;
                const std::string ep = pfx + "mlp.experts." + std::to_string(e) + ".";

                // W13 gate & up FP8 row-shard (full when EP active)
                const size_t w13_g_off = (static_cast<size_t>(le) * 2 * routed_inter_l) * kHiddenSize;
                const size_t w13_u_off = w13_g_off + routed_inter_l * kHiddenSize;
                ok &= ckpt.read_slice(ep + "gate_proj.weight", r_col0 * kHiddenSize,
                                      routed_inter_l * kHiddenSize, h_w13.data() + w13_g_off);
                ok &= ckpt.read_slice(ep + "up_proj.weight", r_col0 * kHiddenSize,
                                      routed_inter_l * kHiddenSize, h_w13.data() + w13_u_off);

                // S13 gate & up F32
                const size_t s13_g_off = (static_cast<size_t>(le) * 2 * routed_n_sc_l) * 16;
                const size_t s13_u_off = s13_g_off + routed_n_sc_l * 16;
                auto load_s13_part = [&](const std::string& nm, float* dst_s) -> bool {
                    const SafetensorEntry* se = ckpt.find(nm);
                    if (!se || !ckpt.read_tensor_host(nm, raw_buf)) return false;
                    f32_buf.resize(4 * 16);
                    convert_to_f32_cpu(raw_buf.data(), se->dtype, f32_buf.data(), 4 * 16);
                    std::memcpy(dst_s, f32_buf.data() + r_sc_r0 * 16, routed_n_sc_l * 16 * sizeof(float));
                    return true;
                };
                ok &= load_s13_part(ep + "gate_proj.weight_scale_inv", h_s13.data() + s13_g_off);
                ok &= load_s13_part(ep + "up_proj.weight_scale_inv",   h_s13.data() + s13_u_off);

                // W2 FP8 col-shard [2048, 512] -> [2048, routed_inter_l]
                if (ok && ckpt.read_tensor_host(ep + "down_proj.weight", raw_buf)) {
                    uint8_t* d_w2 = h_w2.data() + static_cast<size_t>(le) * kHiddenSize * routed_inter_l;
                    if (r_col0 == 0 && routed_inter_l == kMoeInterSize) {
                        std::memcpy(d_w2, raw_buf.data(), static_cast<size_t>(kHiddenSize) * routed_inter_l);
                    } else {
                        for (size_t r = 0; r < kHiddenSize; ++r) {
                            std::memcpy(d_w2 + r * routed_inter_l, raw_buf.data() + r * kMoeInterSize + r_col0, routed_inter_l);
                        }
                    }
                } else {
                    ok = false;
                }

                // S2 F32 col-shard [16, 4] -> [16, routed_n_sc_l]
                if (ok) {
                    const std::string s2_nm = ep + "down_proj.weight_scale_inv";
                    const SafetensorEntry* se = ckpt.find(s2_nm);
                    ok = (se != nullptr) && ckpt.read_tensor_host(s2_nm, raw_buf);
                    if (ok) {
                        f32_buf.resize(16 * 4);
                        convert_to_f32_cpu(raw_buf.data(), se->dtype, f32_buf.data(), 16 * 4);
                        float* d_s2 = h_s2.data() + static_cast<size_t>(le) * 16 * routed_n_sc_l;
                        for (size_t r = 0; r < 16; ++r) {
                            std::memcpy(d_s2 + r * routed_n_sc_l, f32_buf.data() + r * 4 + r_sc_r0, routed_n_sc_l * sizeof(float));
                        }
                    }
                }
            }

            if (ok) {
                ok &= (hipMemcpyAsync(mw.w13_fp8, h_w13.data(), h_w13.size(), hipMemcpyHostToDevice, st) == hipSuccess);
                ok &= (hipMemcpyAsync(mw.s13_f32, h_s13.data(), h_s13.size() * sizeof(float), hipMemcpyHostToDevice, st) == hipSuccess);
                ok &= (hipMemcpyAsync(mw.w2_fp8,  h_w2.data(),  h_w2.size(),  hipMemcpyHostToDevice, st) == hipSuccess);
                ok &= (hipMemcpyAsync(mw.s2_f32,  h_s2.data(),  h_s2.size() * sizeof(float), hipMemcpyHostToDevice, st) == hipSuccess);
                ok &= (hipStreamSynchronize(st) == hipSuccess);
            }

            ok &= load_bf16_row_shard(pfx + "mlp.shared_expert.gate_proj.weight", mw.shared_gu, 0,
                                      shared_inter_l, kHiddenSize, sh_col0);
            ok &= load_bf16_row_shard(pfx + "mlp.shared_expert.up_proj.weight", mw.shared_gu,
                                      shared_inter_l * kHiddenSize * 2, shared_inter_l, kHiddenSize, sh_col0);
            ok &= load_bf16_col_shard(pfx + "mlp.shared_expert.down_proj.weight", mw.shared_dn,
                                      kHiddenSize, kSharedInterSize, sh_col0, shared_inter_l);
            ok &= load_bf16_rep(pfx + "mlp.shared_expert_gate.weight", mw.shared_gate, 0, kHiddenSize);
            return ok;
        };

        bool ok = true;
        if (is_first || (is_last && do_mtp)) {
            const std::string emb_name = ckpt.has("model.language_model.embed_tokens.weight")
                ? "model.language_model.embed_tokens.weight" : "model.embed_tokens.weight";
            ok &= load_bf16_rep(emb_name, rw.embed_tokens, 0, static_cast<size_t>(m.vocab_size) * kHiddenSize);
        }
        if (ok && is_last) {
            ok &= load_bf16_row_shard("lm_head.weight", rw.lm_head, 0, vocab_l, kHiddenSize,
                                      static_cast<size_t>(tp_rank) * vocab_l);
            ok &= load_hc("model.language_model.hyper_connection_mixer.", false, rw.hc_mixer);
        }

        for (int l = range.start; l < range.end && ok; ++l) {
            const std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
            auto& lw = rw.layers[l];
            ok &= load_hc(pfx + "attn_hyper_connection.", true, lw.attn_hc);
            ok &= load_hc(pfx + "mlp_hyper_connection.",  true, lw.mlp_hc);
            ok &= lw.is_full_attn ? load_fa(pfx, lw.full_attn) : load_la(pfx, lw.linear_attn);
            ok &= load_moe(pfx, lw.moe);
        }

        if (ok && do_ple && owns_ple) {
            const std::string ple_pfx = "model.language_model.layers." + std::to_string(kPleLayerIdx) + ".ple.";
            const int shards_per_rank = kPleNumShards / tp;
            const int s0 = tp_rank * shards_per_rank;
            const size_t shard_bytes = static_cast<size_t>(kPleRowsPerShard) * kPleHeadDim;
            for (int ls = 0; ls < shards_per_rank && ok; ++ls) {
                const std::string sn = ple_pfx + "ple_embedding.ngram_embedding.shard_" +
                                       std::to_string(s0 + ls) + ".weight";
                if (rw.ple.ngram_fp8_host != nullptr) {
                    ok &= ckpt.read_slice(sn, 0, shard_bytes,
                                          rw.ple.ngram_fp8_host + static_cast<size_t>(ls) * shard_bytes);
                } else {
                    raw_buf.resize(shard_bytes);
                    ok &= ckpt.read_slice(sn, 0, shard_bytes, raw_buf.data());
                    if (ok) {
                        ok &= (hipMemcpyAsync(rw.ple.ngram_fp8 + static_cast<size_t>(ls) * shard_bytes,
                                              raw_buf.data(), shard_bytes, hipMemcpyHostToDevice, st) == hipSuccess) &&
                              (hipStreamSynchronize(st) == hipSuccess);
                    }
                }
            }
            const std::string ws_name = ckpt.has(ple_pfx + "ple_embedding.ngram_embedding.weight_scale")
                ? (ple_pfx + "ple_embedding.ngram_embedding.weight_scale")
                : (ple_pfx + "ple_embedding.weight_scale");
            if (ok) {
                const SafetensorEntry* wse = ckpt.find(ws_name);
                ok = (wse != nullptr) && ckpt.read_tensor_host(ws_name, raw_buf);
                if (ok) {
                    float ws = 0.005126953125f;
                    convert_to_f32_cpu(raw_buf.data(), wse->dtype, &ws, 1);
                    rw.ple.weight_scale = ws;
                    if (tp_rank == 0) host_ple_scale_ = ws;
                }
            }
            auto load_i64 = [&](const std::string& nm, int64_t* dst, size_t cnt) -> bool {
                if (!ckpt.read_tensor_host(nm, raw_buf) || raw_buf.size() < cnt * sizeof(int64_t)) return false;
                return hipMemcpyAsync(dst, raw_buf.data(), cnt * sizeof(int64_t), hipMemcpyHostToDevice, st) == hipSuccess &&
                       hipStreamSynchronize(st) == hipSuccess;
            };
            ok &= load_i64(ple_pfx + "ple_embedding.layer_multipliers",       rw.ple.multipliers, kPleNgramSize);
            ok &= load_i64(ple_pfx + "ple_embedding.ngram_heads_vocab_sizes", rw.ple.vocab_sizes, kPleNumHeads);
            ok &= load_i64(ple_pfx + "ple_embedding.ngram_heads_offsets",     rw.ple.offsets,     kPleNumHeads);
            ok &= load_bf16_rep(ple_pfx + "key_proj.weight",   rw.ple.key_val_proj, 0,
                                static_cast<size_t>(kHcHiddenSize) * kPleEmbedDim);
            ok &= load_bf16_rep(ple_pfx + "value_proj.weight", rw.ple.key_val_proj,
                                static_cast<size_t>(kHcHiddenSize) * kPleEmbedDim * 2,
                                static_cast<size_t>(kHiddenSize) * kPleEmbedDim);
            ok &= load_bf16_rep(ple_pfx + "norm_key.weight",   rw.ple.norm_key,   0, kHcHiddenSize);
            ok &= load_bf16_rep(ple_pfx + "norm_query.weight", rw.ple.norm_query, 0, kHcHiddenSize);
            ok &= load_bf16_rep(ple_pfx + "norm_conv.weight",  rw.ple.norm_conv,  0, kHcHiddenSize);
            ok &= load_bf16_rep(ple_pfx + "conv1d.weight",     rw.ple.conv1d_w,   0,
                                static_cast<size_t>(kHcHiddenSize) * kPleConvKernel);
            if (ok) rw.ple.loaded = true;
        }

        if (ok && do_mtp && is_last) {
            auto& mtp = rw.mtp;
            ok &= load_bf16_rep("mtp.pre_fc_norm_embedding.weight", mtp.pre_fc_norm_embed,  0, kHiddenSize);
            ok &= load_bf16_rep("mtp.pre_fc_norm_hidden.weight",    mtp.pre_fc_norm_hidden, 0, kHcHiddenSize);
            ok &= load_bf16_rep("mtp.fc_embedding.weight",          mtp.fc_embed,  0, static_cast<size_t>(kHiddenSize) * kHiddenSize);
            ok &= load_bf16_rep("mtp.fc_hidden.weight",             mtp.fc_hidden, 0, static_cast<size_t>(kHiddenSize) * kHiddenSize);
            ok &= load_hc("mtp.layers.0.attn_hyper_connection.", true, mtp.attn_hc);
            ok &= load_hc("mtp.layers.0.mlp_hyper_connection.",  true, mtp.mlp_hc);
            ok &= load_fa("mtp.layers.0.", mtp.full_attn);
            ok &= load_moe("mtp.layers.0.", mtp.moe);
            ok &= load_hc("mtp.hyper_connection_mixer.", false, mtp.hc_mixer);
            if (ok) mtp.loaded = true;
        }

        if (!ok) load_ok.store(false, std::memory_order_release);
    });

    if (!load_ok.load()) {
        free_weights(ctx);
        return false;
    }

    // 3. Finalize UVA P2P / host-mapped PLE table pointers across stage-local TP peers!
    rebuild_ple_ptrs(ctx);
    weights_loaded_ = true;
    spec_loaded_    = do_mtp && weights_[ctx.last_stage_root()].mtp.loaded;
    sleep_level_    = 0;

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "[sybila][qwen4] Loaded 40L + PLE(%s) + MTP(%d) across PP=%d x TP=%d (EP=%d) in %.2fs\n",
        !do_ple ? "off" : (cfg.ple_on_host ? "host" : "vram"),
        spec_loaded_ ? 1 : 0, pp, tp, ep_size_, secs);
    return true;
}

// ============================================================================
// State Pools + RoPE Table + Prefix Cache Allocation
// ============================================================================

bool Qwen4Arch::alloc_state_pools(GpuContext& ctx,
                                  int max_reqs,
                                  int max_blocks,
                                  int max_blocks_per_req,
                                  int prefix_cache_slots)
{
    tp_size_     = ctx.tp_size;
    pp_size_     = std::max(ctx.pp_size, 1);
    total_ranks_ = ctx.total_ranks;
    const int tp = tp_size_;
    const int pp = pp_size_;
    const auto& cfg = ctx.cfg;
    const auto& m   = ctx.manifest;
    const int gdn_cd_l = kGdnConvDim / tp;
    const int gdn_vh_l = kGdnNumVHeads / tp;
    const int kvh_l    = attn_kv_heads_local(tp);
    const bool kv_nvfp4 = cfg.kv_quant;
    const size_t kv_tok_bytes = kv_nvfp4 ? static_cast<size_t>(kKvNvfp4TokBytes)
                                         : (static_cast<size_t>(kAttnHeadDim) * sizeof(uint16_t));
    const size_t kv_blk_bytes  = static_cast<size_t>(kvh_l) * kKvBlockSize * kv_tok_bytes;
    const size_t qsa_blk_bytes = static_cast<size_t>(kKvBlockSize / kQsaCompressRatio) *
                                 static_cast<size_t>(kQsaIndexerHeadDim) * sizeof(uint16_t);
    const bool alloc_qsa = (cfg.max_seq_len > kQsaBudget);
    const bool alloc_mtp = spec_loaded_ || cfg.load_spec;

    // Precompute RoPE cos_sin table [max_pos, 64] FP32
    const int max_pos = std::max(cfg.max_seq_len + 256, 32768);
    constexpr int kHalfRope = kAttnRotaryDim / 2;
    double inv_freq[kHalfRope];
    const double theta = (m.rope_theta > 0.0f) ? static_cast<double>(m.rope_theta) : 1.0e7;
    for (int i = 0; i < kHalfRope; ++i) {
        inv_freq[i] = 1.0 / std::pow(theta, (2.0 * static_cast<double>(i)) / static_cast<double>(kAttnRotaryDim));
    }
    std::vector<float> h_cos_sin(static_cast<size_t>(max_pos) * kAttnRotaryDim);
    for (int p = 0; p < max_pos; ++p) {
        float* row = h_cos_sin.data() + static_cast<size_t>(p) * kAttnRotaryDim;
        for (int i = 0; i < kHalfRope; ++i) {
            const double ang = static_cast<double>(p) * inv_freq[i];
            row[i]             = static_cast<float>(std::cos(ang));
            row[kHalfRope + i] = static_cast<float>(std::sin(ang));
        }
    }

    const size_t ple_ngram_elems = static_cast<size_t>(max_reqs) * kStatePoolSlots * kPleNgramCtxLen;
    std::vector<int32_t> h_ple_init(ple_ngram_elems, kPleEosId);

    std::atomic<bool> ok_all{true};
    ctx.parallel_for_ranks([&](int rank) {
        const int stage     = ctx.stage_of(rank);
        const bool is_last  = ctx.is_last_stage(rank);
        const StageLayerRange range = layer_range_for_stage(kNumLayers, pp, stage);
        const bool owns_ple = range.contains(kPleLayerIdx);

        (void)hipSetDevice(cfg.device_ids[static_cast<size_t>(rank)]);
        hipStream_t s = ctx.main_streams[rank];
        ensure_arch_scratch(ctx, rank);

        bool ok = true;
        auto& st = states_[rank];
        st.max_reqs            = max_reqs;
        st.max_blocks          = max_blocks;
        st.max_blocks_per_req  = max_blocks_per_req;
        st.prefix_cache_slots  = prefix_cache_slots;
        st.gdn_conv_dim_local  = gdn_cd_l;
        st.gdn_v_heads_local   = gdn_vh_l;
        st.attn_kv_heads_local = kvh_l;
        st.kv_nvfp4            = kv_nvfp4;
        st.kv_block_bytes      = kv_blk_bytes;
        st.qsa_block_bytes     = alloc_qsa ? qsa_blk_bytes : 0;

        // Upload RoPE cos_sin table
        ok &= (hipMemcpyAsync(arch_arena_[rank].cos_sin, h_cos_sin.data(),
                              h_cos_sin.size() * sizeof(float), hipMemcpyHostToDevice, s) == hipSuccess);

        const size_t gdn_conv_b = static_cast<size_t>(max_reqs) * kStatePoolSlots * gdn_cd_l * kGdnConvStateLen * 2;
        const size_t gdn_ssm_b  = static_cast<size_t>(max_reqs) * kStatePoolSlots * gdn_vh_l * kGdnHeadDim * kGdnHeadDim * sizeof(float);
        for (int l = range.start; l < range.end && ok; ++l) {
            if (is_full_attn_layer(l)) continue;
            const int i = linear_layer_ordinal(l);
            st.gdn_conv_pool[i] = gpu_alloc(gdn_conv_b, true, rank, "gdn_conv_pool");
            st.gdn_ssm_pool[i]  = static_cast<float*>(gpu_alloc(gdn_ssm_b, true, rank, "gdn_ssm_pool"));
            ok = st.gdn_conv_pool[i] && st.gdn_ssm_pool[i];
        }
        if (ok && owns_ple) {
            st.ple_conv_pool  = gpu_alloc(static_cast<size_t>(max_reqs) * kStatePoolSlots * kHcHiddenSize * kPleConvStateLen * 2, true, rank, "ple_conv_pool");
            st.ple_ngram_pool = static_cast<int32_t*>(gpu_alloc(ple_ngram_elems * sizeof(int32_t), false, rank, "ple_ngram_pool"));
            ok = st.ple_conv_pool && st.ple_ngram_pool;
            if (ok) {
                (void)hipMemcpyAsync(st.ple_ngram_pool, h_ple_init.data(),
                                     ple_ngram_elems * sizeof(int32_t), hipMemcpyHostToDevice, s);
            }
        }

        const size_t kv_layer_b = static_cast<size_t>(max_blocks) * kv_blk_bytes;
        for (int l = range.start; l < range.end && ok; ++l) {
            if (!is_full_attn_layer(l)) continue;
            const int i = full_attn_layer_ordinal(l);
            st.k_cache[i] = gpu_alloc(kv_layer_b, true, rank, "k_cache");
            st.v_cache[i] = gpu_alloc(kv_layer_b, true, rank, "v_cache");
            ok = st.k_cache[i] && st.v_cache[i];
        }
        if (ok && is_last && alloc_mtp) {
            st.mtp_k_cache = gpu_alloc(kv_layer_b, true, rank, "mtp_k_cache");
            st.mtp_v_cache = gpu_alloc(kv_layer_b, true, rank, "mtp_v_cache");
            ok = st.mtp_k_cache && st.mtp_v_cache;
        }

        if (ok && alloc_qsa) {
            const size_t raw_b  = static_cast<size_t>(max_reqs) * kQsaRawRingSlots * kQsaIndexerHeadDim * 2;
            const size_t comp_b = static_cast<size_t>(max_blocks) * qsa_blk_bytes;
            for (int l = range.start; l < range.end && ok; ++l) {
                if (!is_full_attn_layer(l)) continue;
                const int i = full_attn_layer_ordinal(l);
                st.qsa_k_raw[i]  = gpu_alloc(raw_b, true, rank, "qsa_raw");
                st.qsa_k_comp[i] = gpu_alloc(comp_b, true, rank, "qsa_comp");
                ok = st.qsa_k_raw[i] && st.qsa_k_comp[i];
            }
            if (ok && is_last && alloc_mtp) {
                st.mtp_qsa_k_raw  = gpu_alloc(raw_b, true, rank, "mtp_qsa_raw");
                st.mtp_qsa_k_comp = gpu_alloc(comp_b, true, rank, "mtp_qsa_comp");
                ok = st.mtp_qsa_k_raw && st.mtp_qsa_k_comp;
            }
        }

        if (ok && prefix_cache_slots > 0) {
            const size_t pc_c = static_cast<size_t>(prefix_cache_slots) * gdn_cd_l * kGdnConvStateLen * 2;
            const size_t pc_s = static_cast<size_t>(prefix_cache_slots) * gdn_vh_l * kGdnHeadDim * kGdnHeadDim * sizeof(float);
            for (int l = range.start; l < range.end && ok; ++l) {
                if (is_full_attn_layer(l)) continue;
                const int i = linear_layer_ordinal(l);
                st.pc_gdn_conv[i] = gpu_alloc(pc_c, true, rank, "pc_gdn_conv");
                st.pc_gdn_ssm[i]  = static_cast<float*>(gpu_alloc(pc_s, true, rank, "pc_gdn_ssm"));
                ok = st.pc_gdn_conv[i] && st.pc_gdn_ssm[i];
            }
            if (ok && owns_ple) {
                st.pc_ple_conv  = gpu_alloc(static_cast<size_t>(prefix_cache_slots) * kHcHiddenSize * kPleConvStateLen * 2, true, rank, "pc_ple_conv");
                st.pc_ple_ngram = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(prefix_cache_slots) * kPleNgramCtxLen * sizeof(int32_t), true, rank, "pc_ple_ng"));
                ok = st.pc_ple_conv && st.pc_ple_ngram;
            }
            if (ok && is_last) {
                st.pc_prev_h = gpu_alloc(static_cast<size_t>(prefix_cache_slots) * kHcHiddenSize * 2, true, rank, "pc_prev_h");
                ok = (st.pc_prev_h != nullptr);
            }
            if (ok && alloc_qsa) {
                const size_t pc_qr = static_cast<size_t>(prefix_cache_slots) * kQsaRawRingSlots * kQsaIndexerHeadDim * 2;
                for (int l = range.start; l < range.end && ok; ++l) {
                    if (!is_full_attn_layer(l)) continue;
                    const int i = full_attn_layer_ordinal(l);
                    st.pc_qsa_k_raw[i] = gpu_alloc(pc_qr, true, rank, "pc_qsa_raw");
                    ok = (st.pc_qsa_k_raw[i] != nullptr);
                }
                if (ok && is_last && alloc_mtp) {
                    st.pc_mtp_qsa_k_raw = gpu_alloc(pc_qr, true, rank, "pc_mtp_qsa_raw");
                    ok = (st.pc_mtp_qsa_k_raw != nullptr);
                }
            }
        }

        if (ok) {
            st.block_table    = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(max_reqs) * max_blocks_per_req * sizeof(int32_t), true, rank, "bt"));
            st.committed_slot = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(max_reqs) * sizeof(int32_t), true, rank, "cslot"));
            st.req_seq_lens   = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(max_reqs) * sizeof(int32_t), true, rank, "rsl"));
            ok = st.block_table && st.committed_slot && st.req_seq_lens;
        }

        (void)hipStreamSynchronize(s);
        if (!ok) ok_all.store(false, std::memory_order_release);
    });

    if (!ok_all.load()) {
        free_state_pools(ctx);
        return false;
    }
    return true;
}

void Qwen4Arch::free_state_pools(GpuContext& ctx) {
    if (total_ranks_ <= 0 && tp_size_ <= 0) return;
    ctx.parallel_for_ranks([&](int rank) {
        (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
        auto& st = states_[rank];
        for (int i = 0; i < kNumLinearLayers; ++i) {
            hip_free_ptr(st.gdn_conv_pool[i]);
            hip_free_ptr(st.gdn_ssm_pool[i]);
            hip_free_ptr(st.pc_gdn_conv[i]);
            hip_free_ptr(st.pc_gdn_ssm[i]);
        }
        hip_free_ptr(st.ple_conv_pool);
        hip_free_ptr(st.ple_ngram_pool);
        hip_free_ptr(st.pc_ple_conv);
        hip_free_ptr(st.pc_ple_ngram);
        hip_free_ptr(st.pc_prev_h);
        for (int i = 0; i < kNumFullAttnLayers; ++i) {
            hip_free_ptr(st.k_cache[i]);
            hip_free_ptr(st.v_cache[i]);
            hip_free_ptr(st.qsa_k_raw[i]);
            hip_free_ptr(st.qsa_k_comp[i]);
            hip_free_ptr(st.pc_qsa_k_raw[i]);
        }
        hip_free_ptr(st.mtp_k_cache);
        hip_free_ptr(st.mtp_v_cache);
        hip_free_ptr(st.mtp_qsa_k_raw);
        hip_free_ptr(st.mtp_qsa_k_comp);
        hip_free_ptr(st.pc_mtp_qsa_k_raw);
        hip_free_ptr(st.block_table);
        hip_free_ptr(st.committed_slot);
        hip_free_ptr(st.req_seq_lens);
        st = RankStatePools{};
        arch_arena_[rank] = ArchScratch{};
        final_h_ptr_[rank] = nullptr;
    });
}

void Qwen4Arch::free_weights(GpuContext& ctx) {
    if (total_ranks_ <= 0 && tp_size_ <= 0) return;
    auto free_hc = [](HcWeights& hc) {
        hip_free_ptr(hc.hc_norm);
        hip_free_ptr(hc.down_inj_w);
        hip_free_ptr(hc.up_w);
    };
    auto free_la = [](LinearAttnWeights& la) {
        hip_free_ptr(la.in_proj_qkvz_ab);
        hip_free_ptr(la.conv1d_w);
        hip_free_ptr(la.neg_exp_A);
        hip_free_ptr(la.dt_bias);
        hip_free_ptr(la.norm_w);
        hip_free_ptr(la.out_proj);
    };
    auto free_fa = [](FullAttnWeights& fa) {
        hip_free_ptr(fa.qkv_proj);
        hip_free_ptr(fa.q_norm);
        hip_free_ptr(fa.k_norm);
        hip_free_ptr(fa.o_proj);
        hip_free_ptr(fa.idx_qk_proj);
        hip_free_ptr(fa.idx_q_norm);
        hip_free_ptr(fa.idx_k_norm);
    };
    auto free_moe = [](MoeWeights& mw) {
        hip_free_ptr(mw.gate_w);
        hip_free_ptr(mw.w13_fp8);
        hip_free_ptr(mw.s13_f32);
        hip_free_ptr(mw.w2_fp8);
        hip_free_ptr(mw.s2_f32);
        hip_free_ptr(mw.shared_gu);
        hip_free_ptr(mw.shared_dn);
        hip_free_ptr(mw.shared_gate);
    };

    ctx.parallel_for_ranks([&](int rank) {
        (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
        auto& rw = weights_[rank];
        hip_free_ptr(rw.embed_tokens);
        hip_free_ptr(rw.lm_head);
        free_hc(rw.hc_mixer);

        auto& p = rw.ple;
        if (p.ngram_fp8_host != nullptr) {
            if (p.ngram_fp8_mmap) {
                (void)hipHostUnregister(p.ngram_fp8_host);
#ifdef __linux__
                if (p.ngram_fp8_bytes > 0) (void)::munmap(p.ngram_fp8_host, p.ngram_fp8_bytes);
#endif
            } else {
                (void)hipHostFree(p.ngram_fp8_host);
            }
            p.ngram_fp8_host = nullptr;
            p.ngram_fp8      = nullptr;
        } else {
            hip_free_ptr(p.ngram_fp8);
        }
        p.ngram_fp8_bytes = 0;
        p.ngram_fp8_mmap  = false;
        hip_free_ptr(p.multipliers);
        hip_free_ptr(p.vocab_sizes);
        hip_free_ptr(p.offsets);
        hip_free_ptr(p.key_val_proj);
        hip_free_ptr(p.norm_key);
        hip_free_ptr(p.norm_query);
        hip_free_ptr(p.norm_conv);
        hip_free_ptr(p.conv1d_w);
        p.loaded = false;

        for (int l = 0; l < kNumLayers; ++l) {
            free_hc(rw.layers[l].attn_hc);
            free_hc(rw.layers[l].mlp_hc);
            free_la(rw.layers[l].linear_attn);
            free_fa(rw.layers[l].full_attn);
            free_moe(rw.layers[l].moe);
        }
        hip_free_ptr(rw.mtp.pre_fc_norm_embed);
        hip_free_ptr(rw.mtp.pre_fc_norm_hidden);
        hip_free_ptr(rw.mtp.fc_embed);
        hip_free_ptr(rw.mtp.fc_hidden);
        free_hc(rw.mtp.attn_hc);
        free_hc(rw.mtp.mlp_hc);
        free_fa(rw.mtp.full_attn);
        free_moe(rw.mtp.moe);
        free_hc(rw.mtp.hc_mixer);
        rw.mtp.loaded = false;
        rw = RankWeights{};
        std::memset(&ple_ptrs_[rank], 0, sizeof(ple_ptrs_[rank]));
        weight_slots_[rank].clear();
        std::vector<uint8_t>().swap(host_weight_slab_[rank]);
    });
    weights_loaded_ = false;
    spec_loaded_    = false;
    sleep_level_    = 0;
}

void Qwen4Arch::free_resources(GpuContext& ctx) {
    if (total_ranks_ <= 0 && tp_size_ <= 0) return;
    free_state_pools(ctx);
    free_weights(ctx);
    tp_size_     = 0;
    pp_size_     = 1;
    ep_size_     = 1;
    total_ranks_ = 0;
}

bool Qwen4Arch::sleep_weights(GpuContext& ctx, int level) {
    if (level != 1 && level != 2) return false;
    if (!weights_loaded_ && sleep_level_ == 0) return false;
    if (total_ranks_ <= 0 || tp_size_ <= 0) return false;
    if (sleep_level_ == level) return true;
    if (sleep_level_ == 2 && level == 1) return false;

    const auto t0 = std::chrono::steady_clock::now();

    if (level == 2) {
        ctx.parallel_for_ranks([&](int rank) {
            (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
            (void)hipDeviceSynchronize();
        });
        free_weights(ctx);
        sleep_level_ = 2;
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[sybila][qwen4] Sleep L2 complete in %.2fs (0 VRAM, 0 host backup)\n", dt);
        return true;
    }

    // Level 1: two-phase atomic GPU -> Host RAM backup + hipFree
    std::atomic<bool> copy_ok{true};
    std::atomic<size_t> total_bytes_all{0};
    ctx.parallel_for_ranks([&](int rank) {
        (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
        (void)hipDeviceSynchronize();
        hipStream_t st = ctx.dma_streams[rank] ? ctx.dma_streams[rank] : ctx.main_streams[rank];

        size_t total_b = 0;
        for (const auto& rec : weight_slots_[rank]) {
            if (rec.get(rec.slot) != nullptr) total_b += rec.bytes;
        }
        try {
            host_weight_slab_[rank].resize(total_b);
        } catch (const std::bad_alloc&) {
            copy_ok.store(false, std::memory_order_release);
            return;
        }

        size_t off = 0;
        bool ok = true;
        for (const auto& rec : weight_slots_[rank]) {
            void* p = rec.get(rec.slot);
            if (p == nullptr || rec.bytes == 0) continue;
            if (hipMemcpyAsync(host_weight_slab_[rank].data() + off, p, rec.bytes,
                               hipMemcpyDeviceToHost, st) != hipSuccess) {
                ok = false;
                break;
            }
            off += rec.bytes;
        }
        if (ok && hipStreamSynchronize(st) != hipSuccess) ok = false;
        if (!ok) {
            copy_ok.store(false, std::memory_order_release);
            return;
        }
        total_bytes_all.fetch_add(total_b, std::memory_order_relaxed);
    });

    if (!copy_ok.load()) {
        for (int r = 0; r < total_ranks_ && r < kMaxTp; ++r) {
            std::vector<uint8_t>().swap(host_weight_slab_[r]);
        }
        return false;
    }

    ctx.parallel_for_ranks([&](int rank) {
        (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
        for (const auto& rec : weight_slots_[rank]) {
            void* p = rec.get(rec.slot);
            if (p != nullptr) {
                (void)hipFree(p);
                rec.set(rec.slot, nullptr);
            }
        }
    });

    sleep_level_ = 1;
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[sybila][qwen4] Sleep L1 complete in %.2fs (%.2f GiB offloaded to host RAM)\n",
                 dt, static_cast<double>(total_bytes_all.load()) / (1024.0 * 1024.0 * 1024.0));
    return true;
}

bool Qwen4Arch::wake_weights(GpuContext& ctx, SafetensorsIndex* ckpt_for_l2) {
    if (sleep_level_ == 0) return true;
    const auto t0 = std::chrono::steady_clock::now();

    if (sleep_level_ == 2) {
        bool ok = false;
        if (ckpt_for_l2 != nullptr) {
            ok = load_weights(ctx, *ckpt_for_l2);
        } else if (!ctx.cfg.model_dir.empty()) {
            SafetensorsIndex tmp_ckpt;
            std::string err;
            if (tmp_ckpt.open(ctx.cfg.model_dir, &err)) {
                ok = load_weights(ctx, tmp_ckpt);
            }
        }
        if (!ok) {
            sleep_level_ = 2;
            return false;
        }
        sleep_level_ = 0;
        return true;
    }

    // Level 1 wake: allocate GPU weight buffers & stream H2D in parallel (rollback-safe!)
    std::atomic<bool> wake_ok{true};
    std::atomic<size_t> total_bytes_all{0};
    ctx.parallel_for_ranks([&](int rank) {
        (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
        hipStream_t st = ctx.dma_streams[rank] ? ctx.dma_streams[rank] : ctx.main_streams[rank];
        const auto& slab = host_weight_slab_[rank];
        size_t off = 0;
        bool ok = true;
        for (const auto& rec : weight_slots_[rank]) {
            if (rec.bytes == 0) continue;
            if (off + rec.bytes > slab.size()) {
                ok = false;
                break;
            }
            void* p = gpu_alloc(rec.bytes, false, rank, "qwen4_wake");
            if (p == nullptr) {
                ok = false;
                break;
            }
            rec.set(rec.slot, p);
            if (hipMemcpyAsync(p, slab.data() + off, rec.bytes,
                               hipMemcpyHostToDevice, st) != hipSuccess) {
                ok = false;
                break;
            }
            off += rec.bytes;
        }
        if (ok && hipStreamSynchronize(st) != hipSuccess) ok = false;
        if (!ok) {
            wake_ok.store(false, std::memory_order_release);
            return;
        }
        total_bytes_all.fetch_add(off, std::memory_order_relaxed);
    });

    if (!wake_ok.load()) {
        ctx.parallel_for_ranks([&](int rank) {
            (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
            for (const auto& rec : weight_slots_[rank]) {
                void* p = rec.get(rec.slot);
                if (p != nullptr) {
                    (void)hipFree(p);
                    rec.set(rec.slot, nullptr);
                }
            }
        });
        return false;
    }

    rebuild_ple_ptrs(ctx);
    for (int r = 0; r < total_ranks_ && r < kMaxTp; ++r) {
        std::vector<uint8_t>().swap(host_weight_slab_[r]);
    }
    sleep_level_ = 0;
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[sybila][qwen4] Wake L1 complete in %.2fs (%.2f GiB restored to GPU)\n",
                 dt, static_cast<double>(total_bytes_all.load()) / (1024.0 * 1024.0 * 1024.0));
    return true;
}

int32_t* Qwen4Arch::block_table_dev(int rank) const { return states_[rank].block_table; }
int32_t* Qwen4Arch::committed_slot_dev(int rank) const { return states_[rank].committed_slot; }
int32_t* Qwen4Arch::req_seq_lens_dev(int rank) const { return states_[rank].req_seq_lens; }
void*    Qwen4Arch::final_hidden_for_spec_dev(int rank) const { return final_h_ptr_[rank]; }
bool     Qwen4Arch::is_spec_loaded() const { return spec_loaded_; }

// ============================================================================
// Internal Helpers: HC Read, Paged QSA (Audit Q2 + Q6!), MoE Sublayer
// ============================================================================

void Qwen4Arch::run_hc_read(GpuContext& ctx, int rank, const HcWeights& hc_w,
                            bool has_inj, int num_tokens, hipStream_t s)
{
    auto& ar = arch_arena_[rank];
    if (num_tokens <= 32) {
        sybila_hc_mix_down_inj(
            ar.h_norm, hc_w.down_inj_w, ar.hc_d,
            has_inj ? ar.hc_inj : nullptr, num_tokens, s);
        sybila_hc_mix_up_reduce(
            ar.hc_d, ar.h_norm, hc_w.up_w, ar.sublayer_in, num_tokens, s);
    } else {
        ctx.rocblas[rank].gemm_bf16_nt(
            ar.h_norm, hc_w.down_inj_w, ar.hc_down_gemm,
            num_tokens, 256, kHcHiddenSize, false);
        sybila_hc_mix_down_inj_post_gemm(
            ar.hc_down_gemm, 256, ar.hc_d, nullptr, num_tokens, s);
        if (has_inj) {
            sybila_hc_inj_4row_bf16(
                ar.h_norm,
                static_cast<const uint16_t*>(hc_w.down_inj_w) + 256ULL * kHcHiddenSize,
                ar.hc_inj, num_tokens, s);
        }
        ctx.rocblas[rank].gemm_bf16_nt(
            ar.hc_d, hc_w.up_w, ar.hc_up_gemm,
            num_tokens, kHcHiddenSize, kHcLowrank, false);
        sybila_hc_mix_up_reduce_post_gemm(
            ar.hc_up_gemm, ar.h_norm, ar.sublayer_in, num_tokens, s);
    }
}

void Qwen4Arch::run_qsa_paged(
    GpuContext& ctx, int rank, const FullAttnWeights& fa_w,
    void* k_raw_ring, void* k_comp_paged,
    const int64_t* pos_dev, const int64_t* mrope_pos_3d_dev,
    const int64_t* rope_delta_dev, const int32_t* req_dev,
    int num_reqs, int num_tokens, int max_ctx_len,
    int single_prefill_req_slot,
    bool update_qsa, bool need_qsa, hipStream_t s)
{
    if (!update_qsa && !need_qsa) return;
    auto& ar = arch_arena_[rank];
    auto& st = states_[rank];

    bf16_gemm(ctx, rank, ar.sublayer_in, fa_w.idx_qk_proj, ar.qsa_qk,
              num_tokens, 640, kHiddenSize, false, true, s);

    if (update_qsa) {
        // Audit Q2 + Q6: Unconditional QSA compressed-K update with 3D M-RoPE & rope_delta!
        sybila_qsa_paged_update(
            ar.qsa_qk, fa_w.idx_k_norm, ar.cos_sin,
            pos_dev, mrope_pos_3d_dev, rope_delta_dev,
            req_dev, st.block_table, st.max_blocks_per_req,
            k_raw_ring, k_comp_paged, num_tokens, s);
    }

    if (need_qsa) {
        const int total_groups = max_ctx_len / kQsaCompressRatio;
        if (num_tokens > 32 && num_reqs == 1 && total_groups > 512) {
            sybila_qsa_prepare_q_norm_bf16(
                ar.qsa_qk, fa_w.idx_q_norm, ar.cos_sin,
                pos_dev, mrope_pos_3d_dev, rope_delta_dev,
                ar.qsa_q_norm, num_tokens, s);
            for (int g0 = 0; g0 < total_groups; g0 += 2048) {
                const int g_cnt = std::min(2048, total_groups - g0);
                sybila_qsa_gather_k_tile_bf16(
                    k_comp_paged, st.block_table, st.max_blocks_per_req,
                    single_prefill_req_slot, g0, g_cnt, ar.qsa_k_tile, s);
                const int is_first = (g0 == 0) ? 1 : 0;
                const int finalize = (g0 + g_cnt >= total_groups) ? 1 : 0;
                for (int t0 = 0; t0 < num_tokens; t0 += 256) {
                    const int T_tile = std::min(256, num_tokens - t0);
                    const uint16_t* q_t0 = static_cast<const uint16_t*>(ar.qsa_q_norm) +
                                           static_cast<size_t>(t0) * 4 * kQsaIndexerHeadDim;
                    ctx.rocblas[rank].gemm_bf16_nt(
                        q_t0, ar.qsa_k_tile, ar.qsa_scores_f32,
                        T_tile * 4, g_cnt, kQsaIndexerHeadDim, true);
                    sybila_qsa_reduce_merge_topk512(
                        ar.qsa_scores_f32, pos_dev + t0, T_tile,
                        g0, g_cnt, is_first, finalize,
                        ar.qsa_top_val + static_cast<size_t>(t0) * 512,
                        ar.qsa_top_idx + static_cast<size_t>(t0) * 512,
                        ar.qsa_topk + static_cast<size_t>(t0) * 2051, s);
                }
            }
        } else {
            sybila_qsa_paged_select_decode(
                ar.qsa_qk, fa_w.idx_q_norm, ar.cos_sin,
                pos_dev, mrope_pos_3d_dev, rope_delta_dev,
                req_dev, st.block_table, st.max_blocks_per_req,
                k_comp_paged, ar.qsa_topk, ar.qsa_scores_f32, num_tokens, s);
        }
    }
}

void Qwen4Arch::run_moe_sublayer(
    GpuContext& ctx, int rank, const MoeWeights& moe,
    int num_tokens, bool overlap_shared, int ev_slot,
    hipStream_t s, hipStream_t aux)
{
    auto& ar = arch_arena_[rank];
    const bool ep_active      = (ep_size_ > 1 && ep_size_ == ctx.tp_size);
    const int  shared_inter_l = kSharedInterSize / ctx.tp_size;
    const int  routed_inter_l = ep_active ? kMoeInterSize : (kMoeInterSize / ctx.tp_size);
    const int  routed_n_sc_l  = moe_scale_n_blocks(routed_inter_l);
    hipStream_t sh_s          = overlap_shared ? aux : s;

    if (overlap_shared) {
        hipEvent_t fev = ctx.aux_fork_ev_ring[rank][ev_slot & 63];
        (void)hipEventRecord(fev, s);
        (void)hipStreamWaitEvent(aux, fev, 0);
    }

    if (!overlap_shared && num_tokens <= 8) {
        sybila_shared_expert_fused_bf16(
            ar.sublayer_in, moe.shared_gu, moe.shared_dn, moe.shared_gate,
            ar.shared_inter, ar.shared_out, num_tokens, kHiddenSize, shared_inter_l, s);
    } else {
        bf16_gemm(ctx, rank, ar.sublayer_in, moe.shared_gu, ar.shared_gu_out,
                  num_tokens, 2 * shared_inter_l, kHiddenSize, false, true, sh_s);
        sybila_swiglu_bf16(ar.shared_gu_out, ar.shared_inter, num_tokens, shared_inter_l, 0.0f, sh_s);
        bf16_gemm(ctx, rank, ar.shared_inter, moe.shared_dn, ar.shared_out,
                  num_tokens, kHiddenSize, shared_inter_l, false, true, sh_s);
        sybila_shared_expert_gate_mul(ar.sublayer_in, moe.shared_gate, ar.shared_out,
                                      num_tokens, kHiddenSize, sh_s);
    }

    sybila_moe_router_topk(
        ar.sublayer_in, moe.gate_w, nullptr, ar.topk_ids, ar.topk_weights,
        num_tokens, kHiddenSize, kNumExperts, kTopK,
        SYBILA_ROUTER_SOFTMAX, ctx.manifest.qwen4.norm_topk_prob ? 1 : 0, 1.0f, s);

    if (ep_active) {
        const ExpertRange er = ep_expert_range(kNumExperts, ep_size_, ctx.tp_rank_of(rank));
        if (num_tokens <= 24) {
            sybila_moe_plan_groups_ep(
                ar.topk_ids, num_tokens, kTopK,
                er.start, er.count,
                ar.ep_local_topk_ids,
                nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr,
                0, s);
            sybila_moe_fp8_g1_swiglu(
                ar.sublayer_in, moe.w13_fp8, moe.s13_f32, ar.ep_local_topk_ids, ar.moe_inter,
                num_tokens, kHiddenSize, routed_inter_l, routed_n_sc_l, kTopK, s);
            sybila_moe_fp8_g2_reduce(
                ar.moe_inter, moe.w2_fp8, moe.s2_f32, ar.ep_local_topk_ids, ar.topk_weights, ar.moe_out_f32,
                num_tokens, kHiddenSize, routed_inter_l, routed_n_sc_l, kTopK, s);
        } else {
            (void)hipMemsetAsync(ar.moe_out_f32, 0,
                                 static_cast<size_t>(num_tokens) * kHiddenSize * sizeof(float), s);
            sybila_moe_plan_groups_ep(
                ar.topk_ids, num_tokens, kTopK,
                er.start, er.count,
                ar.ep_local_topk_ids,
                ar.moe_exp_cnt, ar.moe_exp_off, ar.moe_sorted,
                ar.moe_tile_exp, ar.moe_tile_st, ar.moe_tile_cnt, ar.moe_num_tiles,
                /*tile_m=*/32, s);
            const int max_tiles = (num_tokens * kTopK + 31) / 32 + er.count;
            sybila_moe_fp8_grouped_g1_swiglu(
                ar.sublayer_in, moe.w13_fp8, moe.s13_f32,
                ar.moe_sorted, ar.moe_tile_exp, ar.moe_tile_st, ar.moe_tile_cnt,
                ar.moe_num_tiles, max_tiles, ar.moe_inter,
                kHiddenSize, routed_inter_l, routed_n_sc_l, kTopK, s);
            sybila_moe_fp8_grouped_g2_reduce(
                ar.moe_inter, moe.w2_fp8, moe.s2_f32, ar.moe_sorted, ar.topk_weights,
                ar.moe_tile_exp, ar.moe_tile_st, ar.moe_tile_cnt,
                ar.moe_num_tiles, max_tiles, ar.moe_out_f32,
                kHiddenSize, routed_inter_l, routed_n_sc_l, kTopK, s);
        }
    } else if (num_tokens <= 24) {
        sybila_moe_fp8_g1_swiglu(
            ar.sublayer_in, moe.w13_fp8, moe.s13_f32, ar.topk_ids, ar.moe_inter,
            num_tokens, kHiddenSize, routed_inter_l, routed_n_sc_l, kTopK, s);
        sybila_moe_fp8_g2_reduce(
            ar.moe_inter, moe.w2_fp8, moe.s2_f32, ar.topk_ids, ar.topk_weights, ar.moe_out_f32,
            num_tokens, kHiddenSize, routed_inter_l, routed_n_sc_l, kTopK, s);
    } else {
        (void)hipMemsetAsync(ar.moe_out_f32, 0,
                             static_cast<size_t>(num_tokens) * kHiddenSize * sizeof(float), s);
        sybila_moe_plan_groups(
            ar.topk_ids, num_tokens, kTopK, kNumExperts,
            ar.moe_exp_cnt, ar.moe_exp_off, ar.moe_sorted,
            ar.moe_tile_exp, ar.moe_tile_st, ar.moe_tile_cnt, ar.moe_num_tiles,
            /*tile_m=*/32, s);
        const int max_tiles = (num_tokens * kTopK + 31) / 32 + kNumExperts;
        sybila_moe_fp8_grouped_g1_swiglu(
            ar.sublayer_in, moe.w13_fp8, moe.s13_f32,
            ar.moe_sorted, ar.moe_tile_exp, ar.moe_tile_st, ar.moe_tile_cnt,
            ar.moe_num_tiles, max_tiles, ar.moe_inter,
            kHiddenSize, routed_inter_l, routed_n_sc_l, kTopK, s);
        sybila_moe_fp8_grouped_g2_reduce(
            ar.moe_inter, moe.w2_fp8, moe.s2_f32, ar.moe_sorted, ar.topk_weights,
            ar.moe_tile_exp, ar.moe_tile_st, ar.moe_tile_cnt,
            ar.moe_num_tiles, max_tiles, ar.moe_out_f32,
            kHiddenSize, routed_inter_l, routed_n_sc_l, kTopK, s);
    }

    if (overlap_shared) {
        hipEvent_t jev = ctx.aux_join_ev_ring[rank][ev_slot & 63];
        (void)hipEventRecord(jev, aux);
        (void)hipStreamWaitEvent(s, jev, 0);
    }
}

// ============================================================================
// 40-Layer Qwen4 Target Forward Pass (Single Rank)
// ============================================================================

void Qwen4Arch::forward_target_rank(GpuContext& ctx, int rank, const TargetForwardArgs& args) {
    const int num_tokens = args.num_tokens;
    const int num_reqs   = args.num_reqs;
    if (num_tokens <= 0 || num_reqs <= 0) return;

    ensure_arch_scratch(ctx, rank);

    const bool is_prefill = (args.prefill_mode != 0);
    hipStream_t s =
        (ctx.cfg.enable_track_a_cumask && ctx.track_a_streams_ready &&
         !is_prefill && ctx.main_dec_streams[rank])
            ? ctx.main_dec_streams[rank]
            : ctx.main_streams[rank];
    hipStream_t aux = ctx.aux_streams[rank];
    auto& w  = weights_[rank];
    auto& ca = ctx.arena[rank];
    auto& ar = arch_arena_[rank];
    auto& st = states_[rank];
    const auto& m = ctx.manifest;
    const float eps = (m.rms_norm_eps > 0.0f) ? m.rms_norm_eps : 1.0e-6f;

    const int stage     = ctx.stage_of(rank);
    const int tp_rank   = ctx.tp_rank_of(rank);
    const bool is_first = ctx.is_first_stage(rank);
    const bool is_last  = ctx.is_last_stage(rank);
    const StageLayerRange range = layer_range_for_stage(kNumLayers, std::max(ctx.pp_size, 1), stage);
    const bool owns_ple = range.contains(kPleLayerIdx);

    RankStageTimer timer(args.prof != nullptr && rank == ctx.last_stage_root() && !args.graph_capture_mode, s);

    const bool do_ple = ctx.cfg.load_ple && owns_ple && w.ple.loaded;
    const bool can_dual_stream =
        ctx.cfg.enable_dual_stream && !is_prefill && (num_tokens <= 32) &&
        (aux != nullptr) && (ctx.aux_fork_ev_ring[rank][0] != nullptr);
    const bool overlap_ple    = do_ple && is_first && can_dual_stream;
    const bool overlap_shared = can_dual_stream && (num_tokens > 8);

    const int tp            = ctx.tp_size;
    const int gdn_ipr       = gdn_in_proj_rows(tp);
    const int gdn_k_heads_l = kGdnNumKHeads / tp;
    const int gdn_v_heads_l = kGdnNumVHeads / tp;
    const int gdn_val_dim_l = kGdnValDim / tp;
    const int gdn_z_offset  = kGdnConvDim / tp;

    const int q_heads_l   = kAttnNumQHeads / tp;
    const int kv_heads_l  = attn_kv_heads_local(tp);
    const int qkv_r       = attn_qkv_rows(tp);
    const int attn_splits = choose_attn_splits(is_prefill, args.max_ctx_len);
    const int kv_nvfp4    = ctx.cfg.kv_quant ? 1 : 0;

    const int64_t* mrope_ptr = args.use_mrope ? ca.step_mrope_pos_3d : nullptr;
    const int64_t* delta_ptr = (!args.use_mrope && args.use_rope_delta) ? ca.step_rope_delta_dev : nullptr;

    // 0. Stage Entry: Stage 0 embeds + 4x widens + L0 hc_norm; stages 1..PP-1 consume pp_in zero-copy!
    void* pp_in  = (!is_first) ? ((args.pp_in_dev  != nullptr) ? args.pp_in_dev  : ca.pp_act_in)  : nullptr;
    void* pp_out = (!is_last)  ? ((args.pp_out_dev != nullptr) ? args.pp_out_dev : ca.pp_act_out) : nullptr;
    void* h_cur  = is_first ? ar.h_a : pp_in;
    void* h_nxt  = ar.h_b;

    auto advance_h = [&](void* written_dst) {
        void* prev = h_cur;
        h_cur = written_dst;
        h_nxt = (prev == pp_in || prev == pp_out) ? ar.h_a : prev;
        if (h_nxt == h_cur) {
            h_nxt = (h_cur == ar.h_a) ? ar.h_b : ar.h_a;
        }
    };

    if (is_first) {
        sybila_embed_widen_4x_norm(
            ca.step_input_ids,
            w.embed_tokens,
            args.use_mm_embeds ? ca.vis_embeds : nullptr,
            args.use_mm_embeds ? ca.vis_map : nullptr,
            ar.h_a,
            (range.count() > 0) ? w.layers[0].attn_hc.hc_norm : (is_last ? w.hc_mixer.hc_norm : nullptr),
            ar.h_norm,
            num_tokens, kHiddenSize, m.vocab_size, eps, s);

        // Optional L1 PLE overlap behind Layer 0 on aux_stream (dedicated event slot 63)
        if (overlap_ple) {
            (void)hipEventRecord(ctx.aux_fork_ev_ring[rank][63], s);
            (void)hipStreamWaitEvent(aux, ctx.aux_fork_ev_ring[rank][63], 0);
            sybila_ple_hash_and_gather(
                &ple_ptrs_[rank], ca.step_input_ids, ca.step_req_slots, nullptr,
                num_reqs, args.qlen_uniform, kStatePoolSlots,
                st.ple_ngram_pool, st.committed_slot, 0, ar.ple_emb, aux);
            sybila_gemm_bf16_small_m(
                ar.ple_emb, w.ple.key_val_proj, ar.ple_kv_proj,
                num_tokens, kHcHiddenSize + kHiddenSize, kPleEmbedDim, 0, 1, aux);
            (void)hipEventRecord(ctx.aux_join_ev_ring[rank][63], aux);
        }
    } else {
        if (range.count() > 0 && !(range.start == kPleLayerIdx && do_ple)) {
            sybila_gemma_rmsnorm_bf16(
                h_cur, w.layers[range.start].attn_hc.hc_norm, ar.h_norm,
                num_tokens, kHcHiddenSize, kHiddenSize, eps, s);
        } else if (range.count() == 0 && is_last) {
            sybila_gemma_rmsnorm_bf16(
                h_cur, w.hc_mixer.hc_norm, ar.h_norm,
                num_tokens, kHcHiddenSize, kHiddenSize, eps, s);
        }
    }
    timer.mark(StageTag::EmbedPle);

    for (int l = range.start; l < range.end; ++l) {
        const auto& lw = w.layers[l];
        const bool is_stage_tail = (l + 1 == range.end);

        if (l == kPleLayerIdx && do_ple) {
            if (overlap_ple) {
                (void)hipStreamWaitEvent(s, ctx.aux_join_ev_ring[rank][63], 0);
            } else {
                sybila_ple_hash_and_gather(
                    &ple_ptrs_[rank], ca.step_input_ids, ca.step_req_slots,
                    is_prefill ? ca.step_q_start_loc : nullptr,
                    num_reqs, is_prefill ? 0 : args.qlen_uniform, kStatePoolSlots,
                    st.ple_ngram_pool, st.committed_slot, args.prefill_mode, ar.ple_emb, s);
                bf16_gemm(ctx, rank, ar.ple_emb, w.ple.key_val_proj, ar.ple_kv_proj,
                          num_tokens, kHcHiddenSize + kHiddenSize, kPleEmbedDim, false, true, s);
            }
            sybila_ple_gate_conv_add_norm(
                ar.ple_kv_proj, h_cur,
                w.ple.norm_key, w.ple.norm_query, w.ple.norm_conv, w.ple.conv1d_w,
                ca.step_req_slots, is_prefill ? ca.step_q_start_loc : nullptr,
                num_reqs, is_prefill ? 0 : args.qlen_uniform, kStatePoolSlots,
                st.ple_conv_pool, st.committed_slot, args.prefill_mode,
                h_nxt, w.layers[kPleLayerIdx].attn_hc.hc_norm, ar.h_norm, s);
            advance_h(h_nxt);
            timer.mark(StageTag::EmbedPle);
        }

        run_hc_read(ctx, rank, lw.attn_hc, /*has_inj=*/true, num_tokens, s);
        timer.mark(StageTag::HcAr);

        if (!lw.is_full_attn) {
            const int lin_idx = linear_layer_ordinal(l);
            bf16_gemm(ctx, rank, ar.sublayer_in, lw.linear_attn.in_proj_qkvz_ab, ar.gdn_qkvz_ab,
                      num_tokens, gdn_ipr, kHiddenSize, false, true, s);
            if (args.prefill_mode != 0 && num_reqs == 1 && num_tokens >= 64 &&
                ar.gdn_prefill_scratch != nullptr)
            {
                sybila_gdn_chunkwise_prefill(
                    ar.gdn_qkvz_ab, gdn_ipr,
                    lw.linear_attn.conv1d_w, lw.linear_attn.neg_exp_A, lw.linear_attn.dt_bias,
                    args.single_prefill_req_slot, num_tokens,
                    gdn_k_heads_l, gdn_v_heads_l, kStatePoolSlots,
                    st.gdn_conv_pool[lin_idx], st.gdn_ssm_pool[lin_idx],
                    st.committed_slot, args.prefill_mode,
                    ar.gdn_prefill_scratch, ar.gdn_core_out, s);
            } else {
                sybila_gdn_fused_conv_delta(
                    ar.gdn_qkvz_ab, gdn_ipr,
                    lw.linear_attn.conv1d_w, lw.linear_attn.neg_exp_A, lw.linear_attn.dt_bias,
                    ca.step_req_slots, is_prefill ? ca.step_q_start_loc : nullptr,
                    num_reqs, is_prefill ? 0 : args.qlen_uniform,
                    gdn_k_heads_l, gdn_v_heads_l, kStatePoolSlots,
                    st.gdn_conv_pool[lin_idx], st.gdn_ssm_pool[lin_idx],
                    st.committed_slot, args.prefill_mode, ar.gdn_core_out, s);
            }
            sybila_gdn_gated_rmsnorm_sigmoid(
                ar.gdn_core_out, ar.gdn_qkvz_ab, gdn_ipr, gdn_z_offset,
                lw.linear_attn.norm_w, ar.gdn_norm_out, num_tokens, gdn_v_heads_l, eps, s);
            bf16_gemm(ctx, rank, ar.gdn_norm_out, lw.linear_attn.out_proj, ar.sublayer_out,
                      num_tokens, kHiddenSize, gdn_val_dim_l, false, true, s);
            timer.mark(StageTag::LinearAttn);
        } else {
            const int fa_idx = full_attn_layer_ordinal(l);
            bf16_gemm(ctx, rank, ar.sublayer_in, lw.full_attn.qkv_proj, ar.attn_qkv,
                      num_tokens, qkv_r, kHiddenSize, false, true, s);

            sybila_qsa_qkv_norm_rope_kv_insert(
                ar.attn_qkv, qkv_r,
                lw.full_attn.q_norm, lw.full_attn.k_norm, ar.cos_sin,
                ca.step_positions, mrope_ptr, delta_ptr, ca.step_kv_slots,
                st.k_cache[fa_idx], st.v_cache[fa_idx],
                ar.attn_q, ar.attn_gate, num_tokens, q_heads_l, kv_heads_l, kv_nvfp4, s);

            // Audit Q2: UNCONDITIONAL QSA K-update on ALL prefill & decode positions!
            const bool has_qsa = (st.qsa_k_raw[fa_idx] != nullptr &&
                                  st.qsa_k_comp[fa_idx] != nullptr &&
                                  lw.full_attn.idx_qk_proj != nullptr);
            const bool need_qsa = has_qsa &&
                                  (!ctx.cfg.enable_short_bypass || args.max_ctx_len > kQsaBudget);
            const bool update_qsa = has_qsa;

            run_qsa_paged(
                ctx, rank, lw.full_attn,
                st.qsa_k_raw[fa_idx], st.qsa_k_comp[fa_idx],
                ca.step_positions, mrope_ptr, delta_ptr, ca.step_tok_req_slot,
                num_reqs, num_tokens, args.max_ctx_len, args.single_prefill_req_slot,
                update_qsa, need_qsa, s);

            if (is_prefill && num_tokens > 8) {
                sybila_qsa_paged_gqa_prefill_gated(
                    ar.attn_q, ar.attn_gate, st.k_cache[fa_idx], st.v_cache[fa_idx],
                    st.block_table, st.max_blocks_per_req,
                    ca.step_tok_req_slot, ca.step_positions,
                    need_qsa ? ar.qsa_topk : nullptr, need_qsa ? 2051 : 0,
                    ar.attn_out, num_tokens, q_heads_l, kv_heads_l, kv_nvfp4, s);
            } else {
                sybila_qsa_paged_gqa_gated(
                    ar.attn_q, ar.attn_gate, st.k_cache[fa_idx], st.v_cache[fa_idx],
                    st.block_table, st.max_blocks_per_req,
                    ca.step_tok_req_slot, ca.step_positions,
                    need_qsa ? ar.qsa_topk : nullptr, need_qsa ? 2051 : 0,
                    ar.attn_split_m, ar.attn_split_l, ar.attn_split_o, ar.attn_out,
                    num_tokens, q_heads_l, kv_heads_l, attn_splits, kv_nvfp4, s);
            }
            bf16_gemm(ctx, rank, ar.attn_out, lw.full_attn.o_proj, ar.sublayer_out,
                      num_tokens, kHiddenSize, q_heads_l * kAttnHeadDim, false, true, s);
            timer.mark(StageTag::FullAttn);
        }

        // Fused Attention xGMI AllReduce + HC Combine + MLP hc_norm
        sybila_xgmi_ar_hc_combine_norm(
            &ctx.xgmi_peers[rank], ar.sublayer_out, 0, nullptr, nullptr,
            h_cur, ar.hc_inj, h_nxt, lw.mlp_hc.hc_norm, ar.h_norm,
            num_tokens, kHiddenSize, eps, ctx.xgmi[rank].seq_cnt, s);
        advance_h(h_nxt);
        timer.mark(StageTag::HcAr);

        run_hc_read(ctx, rank, lw.mlp_hc, /*has_inj=*/true, num_tokens, s);
        timer.mark(StageTag::HcAr);

        const bool overlap_shared_l = overlap_shared && !(l == 0 && overlap_ple);
        run_moe_sublayer(ctx, rank, lw.moe, num_tokens, overlap_shared_l, l, s, aux);
        timer.mark(StageTag::Moe);

        const void* next_norm_w = nullptr;
        if (!is_stage_tail) {
            if (l == (kPleLayerIdx - 1) && do_ple) {
                next_norm_w = nullptr;
            } else {
                next_norm_w = w.layers[l + 1].attn_hc.hc_norm;
            }
        } else if (is_last) {
            next_norm_w = w.hc_mixer.hc_norm;
        }
        // On non-final stage tail, write updated 4-stream HC directly into pp_out!
        void* mlp_dst = (is_stage_tail && !is_last && pp_out != nullptr) ? pp_out : h_nxt;
        sybila_xgmi_ar_hc_combine_norm(
            &ctx.xgmi_peers[rank], ar.moe_out_f32, 1, ar.shared_out, nullptr,
            h_cur, ar.hc_inj, mlp_dst, next_norm_w, next_norm_w ? ar.h_norm : nullptr,
            num_tokens, kHiddenSize, eps, ctx.xgmi[rank].seq_cnt, s);
        advance_h(mlp_dst);
        timer.mark(StageTag::HcAr);
    }

    if (!is_last) {
        if (pp_out != nullptr && h_cur != pp_out) {
            (void)hipMemcpyAsync(
                pp_out, h_cur,
                static_cast<size_t>(num_tokens) * kHcHiddenSize * sizeof(uint16_t),
                hipMemcpyDeviceToDevice, s);
        }
        timer.finalize(args.prof);
        return;
    }

    // Save 4-stream HC state for MTP (works uniformly for prefill & decode!)
    if (args.capture_h_for_spec && ca.mtp_saved_target_h != nullptr) {
        (void)hipMemcpyAsync(
            ca.mtp_saved_target_h, h_cur,
            static_cast<size_t>(num_tokens) * kHcHiddenSize * sizeof(uint16_t),
            hipMemcpyDeviceToDevice, s);
    }

    // Terminal hyper_connection_mixer
    run_hc_read(ctx, rank, w.hc_mixer, /*has_inj=*/false, num_tokens, s);
    timer.mark(StageTag::HcAr);

    if (args.run_lm_head && args.lm_head_num_toks > 0) {
        const uint16_t* x_lm = static_cast<const uint16_t*>(ar.sublayer_in) +
                               static_cast<size_t>(args.lm_head_tok_offset) * kHiddenSize;
        const int vocab_local = ctx.cfg.vocab_local(m);
        if (!args.output_full_logits) {
            sybila_lm_head_greedy_argmax_f32(
                x_lm, w.lm_head, ca.lm_row_best,
                args.lm_head_num_toks, kHiddenSize, vocab_local, tp_rank * vocab_local, s);
            sybila_xgmi_argmax_reduce(
                &ctx.xgmi_peers[rank], ca.lm_row_best, ca.pred_tokens,
                args.lm_head_num_toks, ctx.xgmi[rank].seq_cnt, s);
        } else {
            if (args.lm_head_num_toks <= 8) {
                sybila_lm_head_logits_f32(
                    x_lm, w.lm_head, ca.local_logits_f32,
                    args.lm_head_num_toks, kHiddenSize, vocab_local, s);
            } else if (args.lm_head_num_toks <= 32) {
                sybila_gemm_bf16_small_m(
                    x_lm, w.lm_head, ca.local_logits_f32,
                    args.lm_head_num_toks, vocab_local, kHiddenSize, 1, 1, s);
            } else {
                ctx.rocblas[rank].gemm_bf16_nt(
                    x_lm, w.lm_head, ca.local_logits_f32,
                    args.lm_head_num_toks, vocab_local, kHiddenSize, true);
            }
        }
        timer.mark(StageTag::LmHead);
    }

    timer.finalize(args.prof);
}

// ============================================================================
// 1-Layer Qwen4 MTP Forward Pass (Explicit is_prefill, select_nacc_rows=true!)
// ============================================================================

void Qwen4Arch::forward_mtp_rank(GpuContext& ctx, int rank, const MtpForwardArgs& args) {
    const int num_tokens = args.num_tokens;
    const int num_reqs   = args.num_reqs;
    if (num_tokens <= 0 || num_reqs <= 0 || !ctx.is_last_stage(rank)) return;

    const auto& w   = weights_[rank];
    const auto& mtp = w.mtp;
    if (!mtp.loaded) return;
    const int tp_rank = ctx.tp_rank_of(rank);

    ensure_arch_scratch(ctx, rank);

    hipStream_t s =
        (ctx.cfg.enable_track_a_cumask && ctx.track_a_streams_ready &&
         !args.is_prefill && ctx.main_dec_streams[rank])
            ? ctx.main_dec_streams[rank]
            : ctx.main_streams[rank];
    hipStream_t aux = ctx.aux_streams[rank];
    auto& ca = ctx.arena[rank];
    auto& ar = arch_arena_[rank];
    auto& st = states_[rank];
    const auto& m = ctx.manifest;
    const float eps = (m.rms_norm_eps > 0.0f) ? m.rms_norm_eps : 1.0e-6f;

    const int tp          = ctx.tp_size;
    const int q_heads_l   = kAttnNumQHeads / tp;
    const int kv_heads_l  = attn_kv_heads_local(tp);
    const int qkv_r       = attn_qkv_rows(tp);
    const int kv_nvfp4    = ctx.cfg.kv_quant ? 1 : 0;
    const bool need_lm    = (args.preds_out_dev != nullptr) || args.output_full_logits;
    const int attn_splits = choose_attn_splits(args.is_prefill, args.max_ctx_len);
    const bool overlap_shared =
        ctx.cfg.enable_dual_stream && !args.is_prefill && (num_tokens > 8) && (num_tokens <= 32) &&
        (aux != nullptr) && (ctx.aux_fork_ev_ring[rank][0] != nullptr);

    const int64_t* mrope_ptr = args.use_mrope ? ca.step_mrope_pos_3d : nullptr;
    const int64_t* delta_ptr = nullptr;
    if (!args.use_mrope && args.use_rope_delta) {
        delta_ptr = (args.select_nacc_rows || args.num_tokens != args.num_reqs)
                        ? ca.step_rope_delta_dev
                        : ca.mtp_rope_delta_dev;
    }

    // 1. MTP Input Fusion + mtp.layers.0.attn_hc.hc_norm -> ca.mtp_h_a, ar.h_norm
    if (num_tokens > 32) {
        sybila_qwen4_mtp_pre_fc_norms(
            args.next_ids_dev, w.embed_tokens,
            args.use_mm_embeds ? ca.vis_embeds : nullptr,
            args.use_mm_embeds ? ca.vis_map : nullptr,
            args.h_in_dev, mtp.pre_fc_norm_embed, mtp.pre_fc_norm_hidden,
            ar.mtp_embed_tmp, ar.mtp_hn_tmp, num_tokens, m.vocab_size, s);
        ctx.rocblas[rank].set_stream(s);
        ctx.rocblas[rank].gemm_bf16_nt(
            ar.mtp_embed_tmp, mtp.fc_embed, ar.sublayer_out,
            num_tokens, kHiddenSize, kHiddenSize, false);
        ctx.rocblas[rank].gemm_bf16_nt(
            ar.mtp_hn_tmp, mtp.fc_hidden, ca.mtp_h_a,
            num_tokens * kHcCount, kHiddenSize, kHiddenSize, false);
        sybila_qwen4_mtp_broadcast_add_norm(
            ar.sublayer_out, ca.mtp_h_a, ca.mtp_h_a,
            mtp.attn_hc.hc_norm, ar.h_norm, num_tokens, s);
    } else {
        sybila_qwen4_mtp_input_fuse(
            args.next_ids_dev, w.embed_tokens,
            args.use_mm_embeds ? ca.vis_embeds : nullptr,
            args.use_mm_embeds ? ca.vis_map : nullptr,
            args.h_in_dev, mtp.pre_fc_norm_embed, mtp.pre_fc_norm_hidden,
            mtp.fc_embed, mtp.fc_hidden, ar.mtp_embed_tmp, ar.mtp_hn_tmp,
            ca.mtp_h_a, mtp.attn_hc.hc_norm, ar.h_norm, num_tokens, m.vocab_size, s);
    }

    // 2. Attention Hyper-Connection Read
    run_hc_read(ctx, rank, mtp.attn_hc, /*has_inj=*/true, num_tokens, s);

    // 3. Full Attention on MTP KV Cache + Unconditional QSA Update (Audit Q2 + Q6!)
    bf16_gemm(ctx, rank, ar.sublayer_in, mtp.full_attn.qkv_proj, ar.attn_qkv,
              num_tokens, qkv_r, kHiddenSize, false, true, s);

    sybila_qsa_qkv_norm_rope_kv_insert(
        ar.attn_qkv, qkv_r, mtp.full_attn.q_norm, mtp.full_attn.k_norm, ar.cos_sin,
        args.positions_dev, mrope_ptr, delta_ptr, args.kv_slots_dev,
        st.mtp_k_cache, st.mtp_v_cache,
        ar.attn_q, ar.attn_gate, num_tokens, q_heads_l, kv_heads_l, kv_nvfp4, s);

    const bool has_qsa = (st.mtp_qsa_k_raw != nullptr &&
                          st.mtp_qsa_k_comp != nullptr &&
                          mtp.full_attn.idx_qk_proj != nullptr);
    const bool need_qsa = has_qsa &&
                          (!ctx.cfg.enable_short_bypass || args.max_ctx_len > kQsaBudget);
    const bool update_qsa = has_qsa;

    run_qsa_paged(
        ctx, rank, mtp.full_attn,
        st.mtp_qsa_k_raw, st.mtp_qsa_k_comp,
        args.positions_dev, mrope_ptr, delta_ptr, args.tok_req_slot_dev,
        num_reqs, num_tokens, args.max_ctx_len, args.single_prefill_req_slot,
        update_qsa, need_qsa, s);

    if (args.is_prefill && num_tokens > 8) {
        sybila_qsa_paged_gqa_prefill_gated(
            ar.attn_q, ar.attn_gate, st.mtp_k_cache, st.mtp_v_cache,
            st.block_table, st.max_blocks_per_req,
            args.tok_req_slot_dev, args.positions_dev,
            need_qsa ? ar.qsa_topk : nullptr, need_qsa ? 2051 : 0,
            ar.attn_out, num_tokens, q_heads_l, kv_heads_l, kv_nvfp4, s);
    } else {
        sybila_qsa_paged_gqa_gated(
            ar.attn_q, ar.attn_gate, st.mtp_k_cache, st.mtp_v_cache,
            st.block_table, st.max_blocks_per_req,
            args.tok_req_slot_dev, args.positions_dev,
            need_qsa ? ar.qsa_topk : nullptr, need_qsa ? 2051 : 0,
            ar.attn_split_m, ar.attn_split_l, ar.attn_split_o, ar.attn_out,
            num_tokens, q_heads_l, kv_heads_l, attn_splits, kv_nvfp4, s);
    }
    bf16_gemm(ctx, rank, ar.attn_out, mtp.full_attn.o_proj, ar.sublayer_out,
              num_tokens, kHiddenSize, q_heads_l * kAttnHeadDim, false, true, s);

    // 4. Fused Attention xGMI AR + HC Combine (ca.mtp_h_a -> ca.mtp_h_b) + mtp.mlp_hc.hc_norm
    sybila_xgmi_ar_hc_combine_norm(
        &ctx.xgmi_peers[rank], ar.sublayer_out, 0, nullptr, nullptr,
        ca.mtp_h_a, ar.hc_inj, ca.mtp_h_b, mtp.mlp_hc.hc_norm, ar.h_norm,
        num_tokens, kHiddenSize, eps, ctx.xgmi[rank].seq_cnt, s);

    // 5. MLP HC Read + MoE
    run_hc_read(ctx, rank, mtp.mlp_hc, /*has_inj=*/true, num_tokens, s);
    run_moe_sublayer(ctx, rank, mtp.moe, num_tokens, overlap_shared, 56, s, aux);

    // 6. Fused MoE xGMI AR + HC Combine (ca.mtp_h_b -> hc_dst) + mtp.hc_mixer.hc_norm
    const bool alias_hb = (args.h_out_dev == ca.mtp_h_b);
    void* hc_dst = (args.h_out_dev != nullptr && !alias_hb) ? args.h_out_dev : ca.mtp_h_a;
    const void* next_norm_w = need_lm ? mtp.hc_mixer.hc_norm : nullptr;

    sybila_xgmi_ar_hc_combine_norm(
        &ctx.xgmi_peers[rank], ar.moe_out_f32, 1, ar.shared_out, nullptr,
        ca.mtp_h_b, ar.hc_inj, hc_dst, next_norm_w, next_norm_w ? ar.h_norm : nullptr,
        num_tokens, kHiddenSize, eps, ctx.xgmi[rank].seq_cnt, s);

    if (alias_hb) {
        (void)hipMemcpyAsync(
            args.h_out_dev, ca.mtp_h_a,
            static_cast<size_t>(num_tokens) * kHcHiddenSize * sizeof(uint16_t),
            hipMemcpyDeviceToDevice, s);
    }

    // 7. Terminal mtp.hc_mixer + Shared LM-Head (select_nacc_rows for BOTH greedy & stochastic!)
    if (need_lm) {
        run_hc_read(ctx, rank, mtp.hc_mixer, /*has_inj=*/false, num_tokens, s);

        const void* x_lm = ar.sublayer_in;
        int lm_rows = num_tokens;
        if (args.select_nacc_rows) {
            sybila_gather_selected_rows_bf16(
                ar.sublayer_in, ca.num_accepted, ar.mtp_embed_tmp,
                num_reqs, args.select_mtp_k, kHiddenSize, s);
            x_lm    = ar.mtp_embed_tmp;
            lm_rows = num_reqs;
        }

        const int vocab_local = ctx.cfg.vocab_local(m);
        if (!args.output_full_logits) {
            sybila_lm_head_greedy_argmax_f32(
                x_lm, w.lm_head, ca.lm_row_best,
                lm_rows, kHiddenSize, vocab_local, tp_rank * vocab_local, s);
            sybila_xgmi_argmax_reduce(
                &ctx.xgmi_peers[rank], ca.lm_row_best, args.preds_out_dev,
                lm_rows, ctx.xgmi[rank].seq_cnt, s);
        } else {
            if (lm_rows <= 8) {
                sybila_lm_head_logits_f32(
                    x_lm, w.lm_head, ca.local_logits_f32,
                    lm_rows, kHiddenSize, vocab_local, s);
            } else if (lm_rows <= 32) {
                sybila_gemm_bf16_small_m(
                    x_lm, w.lm_head, ca.local_logits_f32,
                    lm_rows, vocab_local, kHiddenSize, 1, 1, s);
            } else {
                ctx.rocblas[rank].gemm_bf16_nt(
                    x_lm, w.lm_head, ca.local_logits_f32,
                    lm_rows, vocab_local, kHiddenSize, true);
            }
        }
    }
}

// ============================================================================
// Recurrent State Reset, KV Block Copy, PrefixCache Snapshot/Restore & ARC Slices
// ============================================================================

void Qwen4Arch::reset_req_recurrent_state_rank(
    GpuContext& /*ctx*/, int rank, int req_slot, hipStream_t stream)
{
    auto& st = states_[rank];
    if (req_slot < 0 || req_slot >= st.max_reqs) return;

    const size_t c_req_b = static_cast<size_t>(kStatePoolSlots) * st.gdn_conv_dim_local * kGdnConvStateLen * 2;
    const size_t s_req_b = static_cast<size_t>(kStatePoolSlots) * st.gdn_v_heads_local * kGdnHeadDim * kGdnHeadDim * sizeof(float);
    for (int i = 0; i < kNumLinearLayers; ++i) {
        if (st.gdn_conv_pool[i] != nullptr) {
            (void)hipMemsetAsync(static_cast<uint8_t*>(st.gdn_conv_pool[i]) + static_cast<size_t>(req_slot) * c_req_b,
                                 0, c_req_b, stream);
        }
        if (st.gdn_ssm_pool[i] != nullptr) {
            (void)hipMemsetAsync(reinterpret_cast<uint8_t*>(st.gdn_ssm_pool[i]) + static_cast<size_t>(req_slot) * s_req_b,
                                 0, s_req_b, stream);
        }
    }

    if (st.ple_conv_pool != nullptr) {
        const size_t ple_c_b = static_cast<size_t>(kStatePoolSlots) * kHcHiddenSize * kPleConvStateLen * 2;
        (void)hipMemsetAsync(static_cast<uint8_t*>(st.ple_conv_pool) + static_cast<size_t>(req_slot) * ple_c_b,
                             0, ple_c_b, stream);
    }
    if (st.ple_ngram_pool != nullptr) {
        static const std::vector<int32_t> kInitPleNgram(
            static_cast<size_t>(kStatePoolSlots) * kPleNgramCtxLen, kPleEosId);
        (void)hipMemcpyAsync(st.ple_ngram_pool + static_cast<size_t>(req_slot) * kInitPleNgram.size(),
                             kInitPleNgram.data(), kInitPleNgram.size() * sizeof(int32_t),
                             hipMemcpyHostToDevice, stream);
    }

    const size_t qr_b = static_cast<size_t>(kQsaRawRingSlots) * kQsaIndexerHeadDim * 2;
    for (int i = 0; i < kNumFullAttnLayers; ++i) {
        if (st.qsa_k_raw[i] != nullptr) {
            (void)hipMemsetAsync(static_cast<uint8_t*>(st.qsa_k_raw[i]) + static_cast<size_t>(req_slot) * qr_b,
                                 0, qr_b, stream);
        }
    }
    if (st.mtp_qsa_k_raw != nullptr) {
        (void)hipMemsetAsync(static_cast<uint8_t*>(st.mtp_qsa_k_raw) + static_cast<size_t>(req_slot) * qr_b,
                             0, qr_b, stream);
    }

    (void)hipMemsetAsync(st.committed_slot + req_slot, 0, sizeof(int32_t), stream);
    (void)hipMemsetAsync(st.req_seq_lens   + req_slot, 0, sizeof(int32_t), stream);
}

void Qwen4Arch::copy_kv_block_rank(
    GpuContext& /*ctx*/, int rank,
    int32_t src_phys_block, int32_t dst_phys_block, hipStream_t stream)
{
    auto& st = states_[rank];
    if (src_phys_block < 0 || dst_phys_block < 0 || src_phys_block == dst_phys_block) return;

    const size_t s_kv = static_cast<size_t>(src_phys_block) * st.kv_block_bytes;
    const size_t d_kv = static_cast<size_t>(dst_phys_block) * st.kv_block_bytes;
    for (int i = 0; i < kNumFullAttnLayers; ++i) {
        if (st.k_cache[i] != nullptr) {
            (void)hipMemcpyAsync(static_cast<uint8_t*>(st.k_cache[i]) + d_kv,
                                 static_cast<const uint8_t*>(st.k_cache[i]) + s_kv,
                                 st.kv_block_bytes, hipMemcpyDeviceToDevice, stream);
        }
        if (st.v_cache[i] != nullptr) {
            (void)hipMemcpyAsync(static_cast<uint8_t*>(st.v_cache[i]) + d_kv,
                                 static_cast<const uint8_t*>(st.v_cache[i]) + s_kv,
                                 st.kv_block_bytes, hipMemcpyDeviceToDevice, stream);
        }
    }
    if (st.mtp_k_cache != nullptr) {
        (void)hipMemcpyAsync(static_cast<uint8_t*>(st.mtp_k_cache) + d_kv,
                             static_cast<const uint8_t*>(st.mtp_k_cache) + s_kv,
                             st.kv_block_bytes, hipMemcpyDeviceToDevice, stream);
    }
    if (st.mtp_v_cache != nullptr) {
        (void)hipMemcpyAsync(static_cast<uint8_t*>(st.mtp_v_cache) + d_kv,
                             static_cast<const uint8_t*>(st.mtp_v_cache) + s_kv,
                             st.kv_block_bytes, hipMemcpyDeviceToDevice, stream);
    }

    if (st.qsa_block_bytes > 0) {
        const size_t s_q = static_cast<size_t>(src_phys_block) * st.qsa_block_bytes;
        const size_t d_q = static_cast<size_t>(dst_phys_block) * st.qsa_block_bytes;
        for (int i = 0; i < kNumFullAttnLayers; ++i) {
            if (st.qsa_k_comp[i]) {
                (void)hipMemcpyAsync(static_cast<uint8_t*>(st.qsa_k_comp[i]) + d_q,
                                     static_cast<const uint8_t*>(st.qsa_k_comp[i]) + s_q,
                                     st.qsa_block_bytes, hipMemcpyDeviceToDevice, stream);
            }
        }
        if (st.mtp_qsa_k_comp) {
            (void)hipMemcpyAsync(static_cast<uint8_t*>(st.mtp_qsa_k_comp) + d_q,
                                 static_cast<const uint8_t*>(st.mtp_qsa_k_comp) + s_q,
                                 st.qsa_block_bytes, hipMemcpyDeviceToDevice, stream);
        }
    }
}

void Qwen4Arch::snapshot_prefix_slot_rank(
    GpuContext& ctx, int rank,
    int req_slot, int pc_slot,
    int32_t boundary_src_block, int32_t boundary_dst_block,
    int /*boundary_pos*/, hipStream_t stream)
{
    auto& st = states_[rank];
    if (pc_slot < 0 || pc_slot >= st.prefix_cache_slots) return;

    int32_t cslot = 0;
    (void)hipMemcpyAsync(&cslot, st.committed_slot + req_slot, sizeof(int32_t), hipMemcpyDeviceToHost, stream);
    (void)hipStreamSynchronize(stream);
    if (cslot < 0 || cslot >= kStatePoolSlots) cslot = 0;

    const size_t c_slot_b = static_cast<size_t>(st.gdn_conv_dim_local) * kGdnConvStateLen * 2;
    const size_t s_slot_b = static_cast<size_t>(st.gdn_v_heads_local) * kGdnHeadDim * kGdnHeadDim * sizeof(float);
    for (int i = 0; i < kNumLinearLayers; ++i) {
        const size_t src_c = (static_cast<size_t>(req_slot) * kStatePoolSlots + static_cast<size_t>(cslot)) * c_slot_b;
        const size_t src_s = (static_cast<size_t>(req_slot) * kStatePoolSlots + static_cast<size_t>(cslot)) * s_slot_b;
        if (st.pc_gdn_conv[i] != nullptr && st.gdn_conv_pool[i] != nullptr) {
            (void)hipMemcpyAsync(static_cast<uint8_t*>(st.pc_gdn_conv[i]) + static_cast<size_t>(pc_slot) * c_slot_b,
                                 static_cast<const uint8_t*>(st.gdn_conv_pool[i]) + src_c,
                                 c_slot_b, hipMemcpyDeviceToDevice, stream);
        }
        if (st.pc_gdn_ssm[i] != nullptr && st.gdn_ssm_pool[i] != nullptr) {
            (void)hipMemcpyAsync(reinterpret_cast<uint8_t*>(st.pc_gdn_ssm[i]) + static_cast<size_t>(pc_slot) * s_slot_b,
                                 reinterpret_cast<const uint8_t*>(st.gdn_ssm_pool[i]) + src_s,
                                 s_slot_b, hipMemcpyDeviceToDevice, stream);
        }
    }

    const size_t p_idx = static_cast<size_t>(req_slot) * kStatePoolSlots + static_cast<size_t>(cslot);
    if (st.pc_ple_conv != nullptr && st.ple_conv_pool != nullptr) {
        const size_t ple_c_b = static_cast<size_t>(kHcHiddenSize) * kPleConvStateLen * 2;
        (void)hipMemcpyAsync(static_cast<uint8_t*>(st.pc_ple_conv) + static_cast<size_t>(pc_slot) * ple_c_b,
                             static_cast<const uint8_t*>(st.ple_conv_pool) + p_idx * ple_c_b,
                             ple_c_b, hipMemcpyDeviceToDevice, stream);
    }
    if (st.pc_ple_ngram != nullptr && st.ple_ngram_pool != nullptr) {
        const size_t ple_ng_b = static_cast<size_t>(kPleNgramCtxLen) * sizeof(int32_t);
        (void)hipMemcpyAsync(reinterpret_cast<uint8_t*>(st.pc_ple_ngram) + static_cast<size_t>(pc_slot) * ple_ng_b,
                             reinterpret_cast<const uint8_t*>(st.ple_ngram_pool) + p_idx * ple_ng_b,
                             ple_ng_b, hipMemcpyDeviceToDevice, stream);
    }

    const size_t qr_b = static_cast<size_t>(kQsaRawRingSlots) * kQsaIndexerHeadDim * 2;
    for (int i = 0; i < kNumFullAttnLayers; ++i) {
        if (st.pc_qsa_k_raw[i] != nullptr && st.qsa_k_raw[i] != nullptr) {
            (void)hipMemcpyAsync(static_cast<uint8_t*>(st.pc_qsa_k_raw[i]) + static_cast<size_t>(pc_slot) * qr_b,
                                 static_cast<const uint8_t*>(st.qsa_k_raw[i]) + static_cast<size_t>(req_slot) * qr_b,
                                 qr_b, hipMemcpyDeviceToDevice, stream);
        }
    }
    if (st.pc_mtp_qsa_k_raw != nullptr && st.mtp_qsa_k_raw != nullptr) {
        (void)hipMemcpyAsync(static_cast<uint8_t*>(st.pc_mtp_qsa_k_raw) + static_cast<size_t>(pc_slot) * qr_b,
                             static_cast<const uint8_t*>(st.mtp_qsa_k_raw) + static_cast<size_t>(req_slot) * qr_b,
                             qr_b, hipMemcpyDeviceToDevice, stream);
    }

    if (st.pc_prev_h != nullptr && ctx.arena[rank].prefill_prev_h != nullptr) {
        const size_t h_b = static_cast<size_t>(kHcHiddenSize) * sizeof(uint16_t);
        (void)hipMemcpyAsync(static_cast<uint8_t*>(st.pc_prev_h) + static_cast<size_t>(pc_slot) * h_b,
                             static_cast<const uint8_t*>(ctx.arena[rank].prefill_prev_h) + static_cast<size_t>(req_slot) * h_b,
                             h_b, hipMemcpyDeviceToDevice, stream);
    }

    if (boundary_src_block >= 0 && boundary_dst_block >= 0) {
        copy_kv_block_rank(ctx, rank, boundary_src_block, boundary_dst_block, stream);
    }
}

void Qwen4Arch::restore_prefix_slot_rank(
    GpuContext& ctx, int rank,
    int pc_slot, int req_slot,
    int32_t boundary_src_block, int32_t boundary_dst_block,
    hipStream_t stream)
{
    auto& st = states_[rank];
    if (pc_slot < 0 || pc_slot >= st.prefix_cache_slots) return;

    // Restore into slot 0 and set committed_slot[req_slot] = 0
    const size_t c_slot_b = static_cast<size_t>(st.gdn_conv_dim_local) * kGdnConvStateLen * 2;
    const size_t s_slot_b = static_cast<size_t>(st.gdn_v_heads_local) * kGdnHeadDim * kGdnHeadDim * sizeof(float);
    for (int i = 0; i < kNumLinearLayers; ++i) {
        const size_t dst_c = static_cast<size_t>(req_slot) * kStatePoolSlots * c_slot_b;
        const size_t dst_s = static_cast<size_t>(req_slot) * kStatePoolSlots * s_slot_b;
        if (st.gdn_conv_pool[i] != nullptr && st.pc_gdn_conv[i] != nullptr) {
            (void)hipMemcpyAsync(static_cast<uint8_t*>(st.gdn_conv_pool[i]) + dst_c,
                                 static_cast<const uint8_t*>(st.pc_gdn_conv[i]) + static_cast<size_t>(pc_slot) * c_slot_b,
                                 c_slot_b, hipMemcpyDeviceToDevice, stream);
        }
        if (st.gdn_ssm_pool[i] != nullptr && st.pc_gdn_ssm[i] != nullptr) {
            (void)hipMemcpyAsync(reinterpret_cast<uint8_t*>(st.gdn_ssm_pool[i]) + dst_s,
                                 reinterpret_cast<const uint8_t*>(st.pc_gdn_ssm[i]) + static_cast<size_t>(pc_slot) * s_slot_b,
                                 s_slot_b, hipMemcpyDeviceToDevice, stream);
        }
    }

    const size_t p_idx = static_cast<size_t>(req_slot) * kStatePoolSlots;
    if (st.ple_conv_pool != nullptr && st.pc_ple_conv != nullptr) {
        const size_t ple_c_b = static_cast<size_t>(kHcHiddenSize) * kPleConvStateLen * 2;
        (void)hipMemcpyAsync(static_cast<uint8_t*>(st.ple_conv_pool) + p_idx * ple_c_b,
                             static_cast<const uint8_t*>(st.pc_ple_conv) + static_cast<size_t>(pc_slot) * ple_c_b,
                             ple_c_b, hipMemcpyDeviceToDevice, stream);
    }
    if (st.ple_ngram_pool != nullptr && st.pc_ple_ngram != nullptr) {
        const size_t ple_ng_b = static_cast<size_t>(kPleNgramCtxLen) * sizeof(int32_t);
        (void)hipMemcpyAsync(reinterpret_cast<uint8_t*>(st.ple_ngram_pool) + p_idx * ple_ng_b,
                             reinterpret_cast<const uint8_t*>(st.pc_ple_ngram) + static_cast<size_t>(pc_slot) * ple_ng_b,
                             ple_ng_b, hipMemcpyDeviceToDevice, stream);
    }

    const size_t qr_b = static_cast<size_t>(kQsaRawRingSlots) * kQsaIndexerHeadDim * 2;
    for (int i = 0; i < kNumFullAttnLayers; ++i) {
        if (st.qsa_k_raw[i] != nullptr && st.pc_qsa_k_raw[i] != nullptr) {
            (void)hipMemcpyAsync(static_cast<uint8_t*>(st.qsa_k_raw[i]) + static_cast<size_t>(req_slot) * qr_b,
                                 static_cast<const uint8_t*>(st.pc_qsa_k_raw[i]) + static_cast<size_t>(pc_slot) * qr_b,
                                 qr_b, hipMemcpyDeviceToDevice, stream);
        }
    }
    if (st.mtp_qsa_k_raw != nullptr && st.pc_mtp_qsa_k_raw != nullptr) {
        (void)hipMemcpyAsync(static_cast<uint8_t*>(st.mtp_qsa_k_raw) + static_cast<size_t>(req_slot) * qr_b,
                             static_cast<const uint8_t*>(st.pc_mtp_qsa_k_raw) + static_cast<size_t>(pc_slot) * qr_b,
                             qr_b, hipMemcpyDeviceToDevice, stream);
    }

    if (st.pc_prev_h != nullptr && ctx.arena[rank].prefill_prev_h != nullptr) {
        const size_t h_b = static_cast<size_t>(kHcHiddenSize) * sizeof(uint16_t);
        (void)hipMemcpyAsync(static_cast<uint8_t*>(ctx.arena[rank].prefill_prev_h) + static_cast<size_t>(req_slot) * h_b,
                             static_cast<const uint8_t*>(st.pc_prev_h) + static_cast<size_t>(pc_slot) * h_b,
                             h_b, hipMemcpyDeviceToDevice, stream);
    }

    (void)hipMemsetAsync(st.committed_slot + req_slot, 0, sizeof(int32_t), stream);

    if (boundary_src_block >= 0 && boundary_dst_block >= 0) {
        copy_kv_block_rank(ctx, rank, boundary_src_block, boundary_dst_block, stream);
    }
}

void Qwen4Arch::get_block_offload_slices(
    int rank, int32_t phys_block,
    std::vector<void*>& ptrs, std::vector<size_t>& sizes) const
{
    ptrs.clear();
    sizes.clear();
    const auto& st = states_[rank];
    if (phys_block < 0 || phys_block >= st.max_blocks) return;

    const size_t kv_off = static_cast<size_t>(phys_block) * st.kv_block_bytes;
    for (int i = 0; i < kNumFullAttnLayers; ++i) {
        if (st.k_cache[i] != nullptr) {
            ptrs.push_back(static_cast<uint8_t*>(st.k_cache[i]) + kv_off);
            sizes.push_back(st.kv_block_bytes);
        }
        if (st.v_cache[i] != nullptr) {
            ptrs.push_back(static_cast<uint8_t*>(st.v_cache[i]) + kv_off);
            sizes.push_back(st.kv_block_bytes);
        }
    }
    if (st.mtp_k_cache != nullptr) {
        ptrs.push_back(static_cast<uint8_t*>(st.mtp_k_cache) + kv_off);
        sizes.push_back(st.kv_block_bytes);
    }
    if (st.mtp_v_cache != nullptr) {
        ptrs.push_back(static_cast<uint8_t*>(st.mtp_v_cache) + kv_off);
        sizes.push_back(st.kv_block_bytes);
    }

    if (st.qsa_block_bytes > 0) {
        const size_t q_off = static_cast<size_t>(phys_block) * st.qsa_block_bytes;
        for (int i = 0; i < kNumFullAttnLayers; ++i) {
            if (st.qsa_k_comp[i]) {
                ptrs.push_back(static_cast<uint8_t*>(st.qsa_k_comp[i]) + q_off);
                sizes.push_back(st.qsa_block_bytes);
            }
        }
        if (st.mtp_qsa_k_comp) {
            ptrs.push_back(static_cast<uint8_t*>(st.mtp_qsa_k_comp) + q_off);
            sizes.push_back(st.qsa_block_bytes);
        }
    }
}

} // namespace sybila
