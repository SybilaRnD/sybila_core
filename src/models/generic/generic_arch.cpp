// sybila_core Model Backend: Universal Parametric Dense & MoE Transformer
// Covers Llama 2/3/3.1/3.2/3.3/4, Qwen2/2.5/3 Dense & MoE, Mistral/Mixtral,
// Gemma 2/3 — 0% Python, PP x TP x EP, Sleep/Wake L1/L2, HIPGraph, Dynamic LoRA.

#include "models/generic/generic_arch.hpp"
#include "models/common/gemm_moe_helpers.hpp"
#include "models/common/hip_mem.hpp"
#include "models/common/kv_block_ops.hpp"
#include "models/common/lora_helpers.hpp"
#include "models/common/stage_timer.hpp"
#include "runtime/mini_json.hpp"
#include "sybila/detail/dtype_conv.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

namespace sybila {

namespace {

constexpr int kFp8BlockSize = 128;

using models_common::hip_free_ptr;
using models_common::StageTag;
using models_common::TrackedWeightBuf;
using RankStageTimer = models_common::RankStageTimer<512>;

inline int get_cached_cu_count(int dev_id) noexcept {
    static std::atomic<int> cached_cus[64]{};
    int dev = dev_id;
    if (dev < 0 || dev >= 64) {
        if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) dev = 0;
    }
    int cu = cached_cus[dev].load(std::memory_order_relaxed);
    if (cu <= 0) {
        int attr = 0;
        if (hipDeviceGetAttribute(&attr, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && attr > 0) {
            cu = attr;
        } else {
            cu = 64;
        }
        cached_cus[dev].store(cu, std::memory_order_relaxed);
    }
    return cu;
}

inline size_t compute_split_slots(int max_toks, int max_dec_toks) noexcept {
    const size_t T  = static_cast<size_t>(std::max(max_toks, 64));
    const size_t TD = static_cast<size_t>(std::max(max_dec_toks, 64));
    return std::max<size_t>(TD * static_cast<size_t>(64), T);
}

inline size_t extra_split_arena_delta_bytes(
    const GenericTransformerParams& p, int tp_size, int max_toks, int max_dec_toks) noexcept
{
    const int    tp        = (tp_size > 0) ? tp_size : 1;
    const size_t T         = static_cast<size_t>(std::max(max_toks, 64));
    const size_t TD        = static_cast<size_t>(std::max(max_dec_toks, 64));
    const size_t QHL       = static_cast<size_t>(p.local_q_heads(tp));
    const size_t HD        = static_cast<size_t>(std::max(p.head_dim, 64));
    const size_t old_slots = std::max<size_t>(TD * static_cast<size_t>(16), T);
    const size_t new_slots = compute_split_slots(max_toks, max_dec_toks);
    if (new_slots <= old_slots) return 0ULL;
    const size_t delta = new_slots - old_slots;
    // Account for attn_split_m, attn_split_l, attn_split_o + 256B bump alignment headroom each
    return align_up(delta * QHL * (2ULL + HD) * sizeof(float) + 3ULL * 256ULL, 4096ULL);
}

inline int choose_decode_splits(
    int max_ctx_len, int num_tokens,
    int q_heads_local, int kv_heads_local,
    size_t max_split_slots, int cu_count, bool kv_fp8) noexcept
{
    if (max_ctx_len <= 256 || num_tokens <= 0) return 1;
    const int cu  = (cu_count > 0) ? cu_count : 64;
    const int gqa = (kv_heads_local > 0 && q_heads_local >= kv_heads_local)
        ? (q_heads_local / kv_heads_local) : 1;
    const int hq_est = ((gqa % 8) == 0) ? 8
                     : ((gqa % 4) == 0) ? 4
                     : ((gqa % 2) == 0) ? 2 : 1;
    const int base_ctas = std::max(1, num_tokens * std::max(1, q_heads_local / hq_est));
    if (base_ctas >= cu) return 1;

    // 16-key MFMA FlashDecoding saturates HBM BW at ~5/8 CU for BF16 (2x bytes/tok, avoids
    // DRAM row-buffer over-contention at >512 concurrent streams) and 1x CU for FP8 KV.
    const int target_ctas = kv_fp8 ? cu : std::max(base_ctas, (cu * 5) / 8);
    const int sp_target   = std::max(1, target_ctas / base_ctas);
    int sp = 1;
    if (max_ctx_len >= 4096) {
        const int ctx_cap = std::max(1, max_ctx_len / 256);
        sp = std::min(sp_target, ctx_cap);
    } else if (max_ctx_len > 1024) {
        sp = std::min(8, sp_target);
    } else {
        sp = std::min(4, sp_target);
    }

    const size_t slot_cap = max_split_slots / static_cast<size_t>(num_tokens);
    if (slot_cap < 1) return 1;
    if (static_cast<size_t>(sp) > slot_cap) {
        sp = static_cast<int>(slot_cap);
    }
    return (sp >= 1) ? sp : 1;
}

inline void* gpu_alloc(size_t bytes, bool zero, int rank, const char* tag) noexcept {
    return models_common::gpu_alloc(bytes, zero, rank, "generic", tag);
}

std::string detect_model_prefix(const SafetensorsIndex& ckpt) {
    static constexpr const char* kCandidates[] = {
        "model.",
        "language_model.model.",
        "model.language_model.",
        "",
    };
    for (const char* pfx : kCandidates) {
        const std::string p(pfx);
        if (ckpt.has(p + "embed_tokens.weight") ||
            ckpt.has(p + "layers.0.input_layernorm.weight")) {
            return p;
        }
    }
    return "model.";
}

std::string find_lm_head_name(const SafetensorsIndex& ckpt, const std::string& pfx) {
    const std::string cands[] = {
        "lm_head.weight",
        "language_model.lm_head.weight",
        "model.lm_head.weight",
        pfx + "lm_head.weight",
    };
    for (const auto& c : cands) {
        if (ckpt.has(c)) return c;
    }
    return {};
}

std::string find_fp8_scale_name(const SafetensorsIndex& ckpt, const std::string& weight_name) {
    const std::string base = (weight_name.size() > 7 &&
                              weight_name.compare(weight_name.size() - 7, 7, ".weight") == 0)
        ? weight_name.substr(0, weight_name.size() - 7)
        : weight_name;
    const std::string cands[] = {
        base + ".weight_scale_inv",
        base + ".scale_inv",
        base + ".weight_scale",
        weight_name + "_scale_inv",
    };
    for (const auto& c : cands) {
        if (ckpt.has(c)) return c;
    }
    return {};
}

// Reads a 2D [N, K] tensor slice [row0 .. row0+rows) x [col0 .. col0+cols) into host BF16.
// Handles BF16, FP16, FP32, and FP8 E4M3FN (+ optional 2D block / per-row / scalar scale).
bool read_2d_slice_bf16(
    const SafetensorsIndex& ckpt,
    const std::string& name,
    int64_t row0, int64_t rows,
    int64_t col0, int64_t cols,
    int fp8_block_size,
    uint16_t* dst_bf16,
    DType* out_src_dtype = nullptr)
{
    const SafetensorEntry* e = ckpt.find(name);
    if (!e || e->shape.size() != 2) return false;
    const int64_t full_n = e->shape[0];
    const int64_t full_k = e->shape[1];
    if (row0 < 0 || rows <= 0 || row0 + rows > full_n ||
        col0 < 0 || cols <= 0 || col0 + cols > full_k) {
        return false;
    }
    if (out_src_dtype) *out_src_dtype = e->dtype;

    const size_t eb = dtype_elem_bytes(e->dtype);
    if (eb == 0) return false;

    // Read contiguous row range [row0 .. row0+rows) of full_k width
    const uint64_t rel_off = static_cast<uint64_t>(row0) * static_cast<uint64_t>(full_k) * eb;
    const uint64_t nbytes  = static_cast<uint64_t>(rows) * static_cast<uint64_t>(full_k) * eb;
    std::vector<uint8_t> raw(static_cast<size_t>(nbytes));
    if (!ckpt.read_slice(name, rel_off, nbytes, raw.data())) return false;

    if (e->dtype == DType::kFP8_E4M3FN) {
        const int bs = (fp8_block_size > 0) ? fp8_block_size : kFp8BlockSize;
        std::vector<float> scale_f32;
        int64_t sc_n = 1;
        int64_t sc_k = 1;
        const std::string sname = find_fp8_scale_name(ckpt, name);
        if (!sname.empty()) {
            const SafetensorEntry* se = ckpt.find(sname);
            std::vector<uint8_t> sraw;
            if (se && ckpt.read_tensor_host(sname, sraw)) {
                const size_t sn = static_cast<size_t>(std::max<int64_t>(se->numel(), 1));
                scale_f32.resize(sn, 1.0f);
                convert_raw_to_f32_cpu(sraw.data(), se->dtype, scale_f32.data(), sn);
                if (se->shape.size() == 2) {
                    sc_n = se->shape[0];
                    sc_k = se->shape[1];
                } else if (se->shape.size() == 1) {
                    sc_n = se->shape[0];
                    sc_k = 1;
                }
            }
        }
        if (scale_f32.empty()) {
            scale_f32.push_back(1.0f);
        }

        for (int64_t r = 0; r < rows; ++r) {
            const int64_t gr = row0 + r;
            int64_t sb_n = (sc_n == full_n) ? gr : (gr / bs);
            if (sb_n >= sc_n) sb_n = sc_n - 1;
            if (sb_n < 0) sb_n = 0;
            const uint8_t* srow = raw.data() + static_cast<size_t>(r) * static_cast<size_t>(full_k) + static_cast<size_t>(col0);
            uint16_t*      drow = dst_bf16 + static_cast<size_t>(r) * static_cast<size_t>(cols);
            for (int64_t c = 0; c < cols; ++c) {
                const int64_t gc = col0 + c;
                int64_t sb_k = (sc_k == full_k) ? gc : (gc / bs);
                if (sb_k >= sc_k) sb_k = sc_k - 1;
                if (sb_k < 0) sb_k = 0;
                const float sc = scale_f32[static_cast<size_t>(sb_n * sc_k + sb_k)];
                drow[c] = f32_to_bf16_rne_cpu(fp8_e4m3fn_to_f32_cpu(srow[c]) * sc);
            }
        }
        return true;
    }

    if (col0 == 0 && cols == full_k) {
        convert_raw_to_bf16_cpu(raw.data(), e->dtype, dst_bf16,
                                static_cast<size_t>(rows) * static_cast<size_t>(cols));
    } else {
        for (int64_t r = 0; r < rows; ++r) {
            const uint8_t* srow = raw.data() +
                (static_cast<size_t>(r) * static_cast<size_t>(full_k) + static_cast<size_t>(col0)) * eb;
            convert_raw_to_bf16_cpu(srow, e->dtype,
                                    dst_bf16 + static_cast<size_t>(r) * static_cast<size_t>(cols),
                                    static_cast<size_t>(cols));
        }
    }
    return true;
}

bool read_1d_slice_bf16(
    const SafetensorsIndex& ckpt,
    const std::string& name,
    int64_t off, int64_t count,
    uint16_t* dst_bf16)
{
    const SafetensorEntry* e = ckpt.find(name);
    if (!e || e->numel() < off + count || count <= 0 || off < 0) return false;
    const size_t eb = dtype_elem_bytes(e->dtype);
    if (eb == 0) return false;
    std::vector<uint8_t> raw(static_cast<size_t>(count) * eb);
    if (!ckpt.read_slice(name, static_cast<uint64_t>(off) * eb,
                         static_cast<uint64_t>(count) * eb, raw.data())) {
        return false;
    }
    convert_raw_to_bf16_cpu(raw.data(), e->dtype, dst_bf16, static_cast<size_t>(count));
    return true;
}

bool read_1d_f32(
    const SafetensorsIndex& ckpt,
    const std::string& name,
    int64_t expected_len,
    std::vector<float>& out)
{
    const SafetensorEntry* e = ckpt.find(name);
    if (!e || e->numel() != expected_len) return false;
    std::vector<uint8_t> raw;
    if (!ckpt.read_tensor_host(name, raw)) return false;
    out.resize(static_cast<size_t>(expected_len));
    convert_raw_to_f32_cpu(raw.data(), e->dtype, out.data(), static_cast<size_t>(expected_len));
    return true;
}

bool check_shape_2d(const SafetensorsIndex& ckpt, const std::string& name,
                    int64_t d0, int64_t d1, bool quiet = false)
{
    const SafetensorEntry* e = ckpt.find(name);
    if (!e) {
        if (!quiet) std::fprintf(stderr, "[sybila][generic] MANIFEST FAIL: Missing '%s'\n", name.c_str());
        return false;
    }
    if (e->shape.size() != 2 || e->shape[0] != d0 || e->shape[1] != d1) {
        if (!quiet) {
            std::fprintf(stderr, "[sybila][generic] MANIFEST FAIL: '%s' shape mismatch (expected [%lld, %lld])\n",
                         name.c_str(), static_cast<long long>(d0), static_cast<long long>(d1));
        }
        return false;
    }
    return true;
}

bool check_shape_1d(const SafetensorsIndex& ckpt, const std::string& name,
                    int64_t d0, bool quiet = false)
{
    const SafetensorEntry* e = ckpt.find(name);
    if (!e) {
        if (!quiet) std::fprintf(stderr, "[sybila][generic] MANIFEST FAIL: Missing '%s'\n", name.c_str());
        return false;
    }
    if (e->numel() != d0) {
        if (!quiet) {
            std::fprintf(stderr, "[sybila][generic] MANIFEST FAIL: '%s' numel=%lld != %lld\n",
                         name.c_str(), static_cast<long long>(e->numel()), static_cast<long long>(d0));
        }
        return false;
    }
    return true;
}

struct MoeExpertLayout {
    bool                 found     = false;
    bool                 is_fused3d = false;
    bool                 is_block_sparse = false;
    GenericWeightQuantKind quant   = GenericWeightQuantKind::kBF16;
    std::string          gate_key_suffix; // e.g. "weight", "weight_packed", "blocks"
    std::string          scale_key_suffix;// e.g. "weight_scale_inv", "weight_scale", "scales"
};

MoeExpertLayout detect_moe_expert_layout(const SafetensorsIndex& ckpt,
                                         const std::string& lpfx,
                                         int hidden_size)
{
    MoeExpertLayout lay;
    // 1. Per-expert mlp.experts.0.gate_proj.*
    const std::string m0 = lpfx + "mlp.experts.0.";
    if (const SafetensorEntry* e = ckpt.find(m0 + "gate_proj.blocks"); e && ckpt.has(m0 + "gate_proj.scales")) {
        lay.found = true; lay.quant = GenericWeightQuantKind::kMXFP4;
        lay.gate_key_suffix = "blocks"; lay.scale_key_suffix = "scales";
        return lay;
    }
    if (const SafetensorEntry* e = ckpt.find(m0 + "gate_proj.weight_packed"); e && ckpt.has(m0 + "gate_proj.weight_scale")) {
        lay.found = true; lay.quant = GenericWeightQuantKind::kMXFP4;
        lay.gate_key_suffix = "weight_packed"; lay.scale_key_suffix = "weight_scale";
        return lay;
    }
    if (const SafetensorEntry* e = ckpt.find(m0 + "gate_proj.weight")) {
        lay.found = true;
        lay.gate_key_suffix = "weight";
        if (e->dtype == DType::kMXFP4_E2M1 ||
            (e->dtype == DType::kU8 && e->shape.size() == 2 && e->shape[1] == hidden_size / 2)) {
            lay.quant = GenericWeightQuantKind::kMXFP4;
            lay.scale_key_suffix = ckpt.has(m0 + "gate_proj.weight_scale") ? "weight_scale" : "scales";
        } else if (e->dtype == DType::kFP8_E4M3FN) {
            lay.quant = GenericWeightQuantKind::kFP8Block128;
            lay.scale_key_suffix = ckpt.has(m0 + "gate_proj.weight_scale_inv") ? "weight_scale_inv" : "scale_inv";
        } else {
            lay.quant = GenericWeightQuantKind::kBF16;
        }
        return lay;
    }

    // 2. Mixtral block_sparse_moe.experts.0.w1.*
    const std::string b0 = lpfx + "block_sparse_moe.experts.0.";
    if (const SafetensorEntry* e = ckpt.find(b0 + "w1.blocks"); e && ckpt.has(b0 + "w1.scales")) {
        lay.found = true; lay.is_block_sparse = true; lay.quant = GenericWeightQuantKind::kMXFP4;
        lay.gate_key_suffix = "blocks"; lay.scale_key_suffix = "scales";
        return lay;
    }
    if (const SafetensorEntry* e = ckpt.find(b0 + "w1.weight_packed"); e && ckpt.has(b0 + "w1.weight_scale")) {
        lay.found = true; lay.is_block_sparse = true; lay.quant = GenericWeightQuantKind::kMXFP4;
        lay.gate_key_suffix = "weight_packed"; lay.scale_key_suffix = "weight_scale";
        return lay;
    }
    if (const SafetensorEntry* e = ckpt.find(b0 + "w1.weight")) {
        lay.found = true; lay.is_block_sparse = true;
        lay.gate_key_suffix = "weight";
        if (e->dtype == DType::kMXFP4_E2M1 ||
            (e->dtype == DType::kU8 && e->shape.size() == 2 && e->shape[1] == hidden_size / 2)) {
            lay.quant = GenericWeightQuantKind::kMXFP4;
            lay.scale_key_suffix = ckpt.has(b0 + "w1.weight_scale") ? "weight_scale" : "scales";
        } else if (e->dtype == DType::kFP8_E4M3FN) {
            lay.quant = GenericWeightQuantKind::kFP8Block128;
            lay.scale_key_suffix = ckpt.has(b0 + "w1.weight_scale_inv") ? "weight_scale_inv" : "scale_inv";
        } else {
            lay.quant = GenericWeightQuantKind::kBF16;
        }
        return lay;
    }

    // 3. 3D fused mlp.experts.gate_up_proj + down_proj (Llama-4 / fused HF checkpoints)
    if (const SafetensorEntry* e = ckpt.find(lpfx + "mlp.experts.gate_up_proj")) {
        lay.found = true;
        lay.is_fused3d = true;
        if (e->dtype == DType::kFP8_E4M3FN) {
            lay.quant = GenericWeightQuantKind::kFP8Block128;
            lay.scale_key_suffix = "weight_scale_inv";
        } else {
            lay.quant = GenericWeightQuantKind::kBF16;
        }
        return lay;
    }

    return lay;
}

} // namespace

// ============================================================================
// Construction, Parameter Resolution & Capabilities
// ============================================================================

GenericTransformerArch::GenericTransformerArch() {
    sync_capabilities(0);
}

GenericTransformerArch::GenericTransformerArch(const GenericTransformerParams& params)
    : params_(params), has_explicit_params_(true)
{
    sync_capabilities(0);
}

void GenericTransformerArch::set_params(const GenericTransformerParams& params,
                                        int hidden_size,
                                        int num_layers) noexcept
{
    params_              = params;
    has_explicit_params_ = true;
    if (hidden_size > 0) hidden_size_ = hidden_size;
    if (num_layers  > 0) num_layers_  = num_layers;
    sync_capabilities(hidden_size_);
}

void GenericTransformerArch::sync_capabilities(int hidden_size) noexcept {
    caps_.family                    = generic_model_family_enum<ModelFamily>();
    caps_.residual_kind             = ResidualKind::kStandard;
    caps_.spec_mode                 = SpecMode::kNone;
    caps_.supports_wide_residual    = false;
    caps_.supports_hyper_connection = false;
    caps_.supports_recurrent_state  = false;
    caps_.supports_mrope            = false;
    caps_.supports_vision           = params_.is_vl_wrapped;
    caps_.supports_engram           = false;
    caps_.supports_ple              = false;
    caps_.supports_dual_stream      = false;
    caps_.supports_track_a_cumask   = false;
    caps_.has_sparse_attention      = false;
    caps_.sparse_budget             = 0;
    caps_.default_spec_k            = 0;
    caps_.kv_block_size             = kKvBlockSize;
    caps_.mtp_state_dim             = (hidden_size > 0) ? hidden_size : hidden_size_;
    caps_.pp_act_dim                = (hidden_size > 0) ? hidden_size : hidden_size_;
    caps_.swa_replay_tokens         = 0;
}

GenericTransformerParams GenericTransformerArch::resolve_params_for_manifest(
    const ModelManifest& m) const
{
    if (has_explicit_params_) {
        return params_;
    }
    if constexpr (requires { m.generic; }) {
        if (m.generic.subfamily != GenericSubFamily::kUnknown && m.generic.head_dim > 0) {
            return m.generic;
        }
    }
    if (!m.model_dir.empty()) {
        json::JsonValue root;
        std::string err;
        if (json::parse_file(m.model_dir + "/config.json", root, &err)) {
            ModelManifest tmp_m = m;
            GenericTransformerParams parsed;
            if (parse_generic_transformer_config(root, tmp_m, parsed, &err)) {
                return parsed;
            }
        }
    }
    return params_;
}

const ModelCapabilities& GenericTransformerArch::capabilities() const {
    return caps_;
}

size_t GenericTransformerArch::kv_bytes_per_token(
    const EngineConfig& cfg, const ModelManifest& m) const
{
    const GenericTransformerParams p = resolve_params_for_manifest(m);
    const int nlayers = (m.num_layers > 0) ? m.num_layers : num_layers_;
    return p.kv_bytes_per_token(cfg.tp_size, cfg.pp_size, cfg.kv_quant, nlayers);
}

size_t GenericTransformerArch::kv_bytes_per_block(
    const EngineConfig& cfg, const ModelManifest& m) const
{
    const GenericTransformerParams p = resolve_params_for_manifest(m);
    const int nlayers = (m.num_layers > 0) ? m.num_layers : num_layers_;
    return p.kv_bytes_per_block(cfg.tp_size, cfg.pp_size, cfg.kv_quant, nlayers);
}

size_t GenericTransformerArch::estimate_non_kv_vram_bytes(
    const EngineConfig& cfg, const ModelManifest& m) const
{
    const GenericTransformerParams p = resolve_params_for_manifest(m);
    const int nlayers = (m.num_layers > 0) ? m.num_layers : num_layers_;
    const int hdim    = (m.hidden_size > 0) ? m.hidden_size : hidden_size_;
    size_t est = p.estimate_non_kv_vram_bytes(
        cfg.tp_size, cfg.pp_size, cfg.ep_size,
        m.vocab_size, hdim, nlayers,
        cfg.max_batch_size, cfg.max_batched_tokens,
        cfg.prefill_chunk_size, cfg.max_seq_len);
    const int max_reqs = std::max(cfg.max_batch_size, 1);
    const int max_dec  = std::max(max_reqs * (kMaxSpecK + 1), kRingMinRows);
    const int max_toks = std::max({cfg.max_batched_tokens, cfg.prefill_chunk_size, max_dec, kRingMinRows});
    est += extra_split_arena_delta_bytes(p, cfg.tp_size, max_toks, max_dec);
    if (cfg.quant_lm_head_mxfp8 && hdim > 0 && (hdim % 32) == 0 && cfg.vocab_local(m) > 0) {
        const size_t vl     = static_cast<size_t>(cfg.vocab_local(m));
        const size_t bf16_b = vl * static_cast<size_t>(hdim) * 2ULL;
        const size_t fp8_b  = vl * static_cast<size_t>(hdim + hdim / 32);
        if (p.tie_word_embeddings && cfg.tp_size == 1 && cfg.pp_size == 1) {
            est += fp8_b;
        } else if (est > (bf16_b - fp8_b)) {
            est -= (bf16_b - fp8_b);
        }
    }
    return est;
}

size_t GenericTransformerArch::extra_arena_bytes(
    const EngineConfig& cfg, const ModelManifest& m,
    int max_toks, int max_dec_toks) const
{
    const GenericTransformerParams p = resolve_params_for_manifest(m);
    const int hdim = (m.hidden_size > 0) ? m.hidden_size : hidden_size_;
    return p.extra_arena_bytes(
        cfg.tp_size, cfg.ep_size, hdim, max_toks, max_dec_toks, cfg.max_seq_len) +
        extra_split_arena_delta_bytes(p, cfg.tp_size, max_toks, max_dec_toks);
}

// ============================================================================
// Zero-GPU Checkpoint Manifest Verification
// ============================================================================

bool GenericTransformerArch::verify_checkpoint_manifest(
    const SafetensorsIndex& ckpt, const ModelManifest& m) const
{
    const GenericTransformerParams p = resolve_params_for_manifest(m);
    const int H = m.hidden_size;
    const int V = m.vocab_size;
    const int L = m.num_layers;
    if (H <= 0 || V <= 0 || L <= 0 || p.head_dim <= 0 ||
        p.num_attention_heads <= 0 || p.num_key_value_heads <= 0) {
        std::fprintf(stderr, "[sybila][generic] MANIFEST FAIL: Invalid model dimensions\n");
        return false;
    }

    const std::string pfx = detect_model_prefix(ckpt);
    bool ok = true;

    ok &= check_shape_2d(ckpt, pfx + "embed_tokens.weight", V, H);
    ok &= check_shape_1d(ckpt, pfx + "norm.weight", H);
    if (!p.tie_word_embeddings) {
        const std::string lmn = find_lm_head_name(ckpt, pfx);
        if (lmn.empty()) {
            std::fprintf(stderr, "[sybila][generic] MANIFEST FAIL: Missing untied lm_head.weight\n");
            return false;
        }
        ok &= check_shape_2d(ckpt, lmn, V, H);
    }

    const int64_t q_dim  = static_cast<int64_t>(p.num_attention_heads) * p.head_dim;
    const int64_t kv_dim = static_cast<int64_t>(p.num_key_value_heads) * p.head_dim;

    for (int l = 0; l < L && ok; ++l) {
        const std::string lp = pfx + "layers." + std::to_string(l) + ".";
        ok &= check_shape_1d(ckpt, lp + "input_layernorm.weight", H);
        ok &= check_shape_1d(ckpt, lp + "post_attention_layernorm.weight", H);
        if (p.has_post_sublayer_norms) {
            ok &= check_shape_1d(ckpt, lp + "pre_feedforward_layernorm.weight", H);
            ok &= check_shape_1d(ckpt, lp + "post_feedforward_layernorm.weight", H);
        }

        // Attention QKV + O
        const std::string ap = lp + "self_attn.";
        if (ckpt.has(ap + "qkv_proj.weight")) {
            ok &= check_shape_2d(ckpt, ap + "qkv_proj.weight", q_dim + 2 * kv_dim, H);
        } else {
            ok &= check_shape_2d(ckpt, ap + "q_proj.weight", q_dim, H);
            ok &= check_shape_2d(ckpt, ap + "k_proj.weight", kv_dim, H);
            ok &= check_shape_2d(ckpt, ap + "v_proj.weight", kv_dim, H);
        }
        ok &= check_shape_2d(ckpt, ap + "o_proj.weight", H, q_dim);

        if (p.use_qk_norm) {
            ok &= check_shape_1d(ckpt, ap + "q_norm.weight", p.head_dim);
            ok &= check_shape_1d(ckpt, ap + "k_norm.weight", p.head_dim);
        }
        if (p.qkv_bias) {
            if (ckpt.has(ap + "qkv_proj.bias")) {
                ok &= check_shape_1d(ckpt, ap + "qkv_proj.bias", q_dim + 2 * kv_dim);
            } else {
                ok &= check_shape_1d(ckpt, ap + "q_proj.bias", q_dim);
                ok &= check_shape_1d(ckpt, ap + "k_proj.bias", kv_dim);
                ok &= check_shape_1d(ckpt, ap + "v_proj.bias", kv_dim);
            }
        }
        if (p.o_proj_bias) {
            ok &= check_shape_1d(ckpt, ap + "o_proj.bias", H);
        }

        // FFN / MoE
        if (p.is_moe_layer(l)) {
            const std::string gate_name = ckpt.has(lp + "mlp.gate.weight")
                ? (lp + "mlp.gate.weight")
                : (lp + "block_sparse_moe.gate.weight");
            ok &= check_shape_2d(ckpt, gate_name, p.num_local_experts, H);

            const MoeExpertLayout lay = detect_moe_expert_layout(ckpt, lp, H);
            if (!lay.found) {
                std::fprintf(stderr, "[sybila][generic] MANIFEST FAIL: Layer %d missing MoE experts\n", l);
                return false;
            }
            if (lay.is_fused3d) {
                const SafetensorEntry* ge = ckpt.find(lp + "mlp.experts.gate_up_proj");
                const SafetensorEntry* de = ckpt.find(lp + "mlp.experts.down_proj");
                if (!ge || !de || ge->shape.size() != 3 || de->shape.size() != 3 ||
                    ge->shape[0] != p.num_local_experts || de->shape[0] != p.num_local_experts) {
                    std::fprintf(stderr, "[sybila][generic] MANIFEST FAIL: Layer %d invalid fused 3D MoE\n", l);
                    return false;
                }
            } else {
                const int64_t mi = p.moe_intermediate_size;
                for (int e = 0; e < p.num_local_experts && ok; ++e) {
                    const std::string ep = lay.is_block_sparse
                        ? (lp + "block_sparse_moe.experts." + std::to_string(e) + ".")
                        : (lp + "mlp.experts." + std::to_string(e) + ".");
                    const std::string gn = ep + (lay.is_block_sparse ? "w1." : "gate_proj.") + lay.gate_key_suffix;
                    const std::string un = ep + (lay.is_block_sparse ? "w3." : "up_proj.")   + lay.gate_key_suffix;
                    const std::string dn = ep + (lay.is_block_sparse ? "w2." : "down_proj.") + lay.gate_key_suffix;
                    if (lay.quant == GenericWeightQuantKind::kMXFP4) {
                        ok &= check_shape_2d(ckpt, gn, mi, H / 2);
                        ok &= check_shape_2d(ckpt, un, mi, H / 2);
                        ok &= check_shape_2d(ckpt, dn, H, mi / 2);
                    } else {
                        ok &= check_shape_2d(ckpt, gn, mi, H);
                        ok &= check_shape_2d(ckpt, un, mi, H);
                        ok &= check_shape_2d(ckpt, dn, H, mi);
                    }
                }
            }
            if (p.shared_expert_intermediate_size > 0) {
                const std::string sp = ckpt.has(lp + "mlp.shared_expert.gate_proj.weight")
                    ? (lp + "mlp.shared_expert.")
                    : (lp + "mlp.shared_experts.");
                ok &= check_shape_2d(ckpt, sp + "gate_proj.weight", p.shared_expert_intermediate_size, H);
                ok &= check_shape_2d(ckpt, sp + "up_proj.weight",   p.shared_expert_intermediate_size, H);
                ok &= check_shape_2d(ckpt, sp + "down_proj.weight", H, p.shared_expert_intermediate_size);
                if (p.has_shared_expert_gate && ckpt.has(lp + "mlp.shared_expert_gate.weight")) {
                    ok &= check_shape_2d(ckpt, lp + "mlp.shared_expert_gate.weight", 1, H);
                }
            }
        } else {
            const int64_t di = p.intermediate_size;
            const std::string mp = lp + "mlp.";
            if (ckpt.has(mp + "gate_up_proj.weight")) {
                ok &= check_shape_2d(ckpt, mp + "gate_up_proj.weight", 2 * di, H);
            } else {
                ok &= check_shape_2d(ckpt, mp + "gate_proj.weight", di, H);
                ok &= check_shape_2d(ckpt, mp + "up_proj.weight",   di, H);
            }
            ok &= check_shape_2d(ckpt, mp + "down_proj.weight", H, di);
        }
    }
    return ok;
}

// ============================================================================
// Multi-Rank PP x TP x EP Weight Loader (BF16 / FP8 Block-128 / MXFP4)
// ============================================================================

bool GenericTransformerArch::load_weights(GpuContext& ctx, SafetensorsIndex& ckpt) {
    const auto t0 = std::chrono::steady_clock::now();
    const EngineConfig& cfg = ctx.cfg;
    const ModelManifest& m  = ctx.manifest;

    params_      = resolve_params_for_manifest(m);
    hidden_size_ = m.hidden_size;
    num_layers_  = m.num_layers;
    tp_size_     = ctx.tp_size;
    pp_size_     = std::max(ctx.pp_size, 1);
    ep_size_     = (cfg.ep_size > 1 && cfg.ep_size == ctx.tp_size && params_.is_moe) ? cfg.ep_size : 1;
    total_ranks_ = ctx.total_ranks;
    sync_capabilities(hidden_size_);

    if (tp_size_ <= 0 || total_ranks_ <= 0 || total_ranks_ > kMaxTp ||
        hidden_size_ <= 0 || num_layers_ <= 0 || m.vocab_size <= 0) {
        std::fprintf(stderr, "[sybila][generic] ERROR: invalid topology or manifest dims\n");
        return false;
    }
    if ((params_.num_attention_heads % tp_size_) != 0) {
        std::fprintf(stderr, "[sybila][generic] ERROR: num_attention_heads=%d not divisible by tp=%d\n",
                     params_.num_attention_heads, tp_size_);
        return false;
    }
    if (params_.num_key_value_heads >= tp_size_ && (params_.num_key_value_heads % tp_size_) != 0) {
        std::fprintf(stderr, "[sybila][generic] ERROR: num_kv_heads=%d not divisible by tp=%d\n",
                     params_.num_key_value_heads, tp_size_);
        return false;
    }
    if ((m.vocab_size % tp_size_) != 0) {
        std::fprintf(stderr, "[sybila][generic] ERROR: vocab_size=%d not divisible by tp=%d\n",
                     m.vocab_size, tp_size_);
        return false;
    }
    if (params_.intermediate_size > 0 && (params_.intermediate_size % tp_size_) != 0) {
        std::fprintf(stderr, "[sybila][generic] ERROR: intermediate_size=%d not divisible by tp=%d\n",
                     params_.intermediate_size, tp_size_);
        return false;
    }
    if (params_.is_moe && ep_size_ == 1 && (params_.moe_intermediate_size % tp_size_) != 0) {
        std::fprintf(stderr, "[sybila][generic] ERROR: moe_intermediate_size=%d not divisible by tp=%d\n",
                     params_.moe_intermediate_size, tp_size_);
        return false;
    }

    const std::string pfx         = detect_model_prefix(ckpt);
    const std::string lm_head_key = find_lm_head_name(ckpt, pfx);
    const bool tied_lm            = params_.tie_word_embeddings || lm_head_key.empty();
    const bool ep_active          = (ep_size_ > 1 && ep_size_ == tp_size_);
    const int  H                  = hidden_size_;
    const int  V                  = m.vocab_size;
    const int  vocab_local        = V / tp_size_;
    const bool quant_lm           = cfg.quant_lm_head_mxfp8 && ((H % 32) == 0) && (vocab_local > 0);
    const int  q_heads_l          = params_.local_q_heads(tp_size_);
    const int  kv_heads_l         = params_.local_kv_heads(tp_size_);
    const int  hd                 = params_.head_dim;
    const int  q_dim_l            = q_heads_l * hd;
    const int  kv_dim_l           = kv_heads_l * hd;
    const int  qkv_rows           = q_dim_l + 2 * kv_dim_l;
    const int  dense_inter_l      = (params_.intermediate_size > 0) ? (params_.intermediate_size / tp_size_) : 0;
    const int  shared_inter_l     = (params_.shared_expert_intermediate_size > 0)
                                    ? (params_.shared_expert_intermediate_size / tp_size_) : 0;

    std::atomic<bool> ok_all{true};

    ctx.parallel_for_ranks([&](int rank) {
        const int  stage    = ctx.stage_of(rank);
        const int  tp_rank  = ctx.tp_rank_of(rank);
        const bool is_first = ctx.is_first_stage(rank);
        const bool is_last  = ctx.is_last_stage(rank);
        const StageLayerRange range = layer_range_for_stage(num_layers_, pp_size_, stage);

        (void)hipSetDevice(cfg.device_ids[static_cast<size_t>(rank)]);
        hipStream_t st = ctx.dma_streams[rank] ? ctx.dma_streams[rank] : ctx.main_streams[rank];

        auto& rw    = weights_[rank];
        auto& slots = sleep_mgr_.slots[rank];
        rw = RankWeights{};
        rw.layers.resize(static_cast<size_t>(num_layers_));
        sleep_mgr_.clear_rank(rank);

        auto alloc_and_track = [&](auto*& field, size_t bytes, const char* tag) -> bool {
            void* p = gpu_alloc(bytes, false, rank, tag);
            if (!p) return false;
            field = static_cast<std::remove_reference_t<decltype(field)>>(p);
            slots.push_back(TrackedWeightBuf::make(field, bytes));
            return true;
        };

        auto upload_bf16_buf = [&](void*& field, const std::vector<uint16_t>& hbuf, const char* tag) -> bool {
            const size_t bytes = hbuf.size() * sizeof(uint16_t);
            if (!alloc_and_track(field, bytes, tag)) return false;
            return hipMemcpyAsync(field, hbuf.data(), bytes, hipMemcpyHostToDevice, st) == hipSuccess;
        };

        auto upload_f32_buf = [&](float*& field, const std::vector<float>& hbuf, const char* tag) -> bool {
            const size_t bytes = hbuf.size() * sizeof(float);
            if (!alloc_and_track(field, bytes, tag)) return false;
            return hipMemcpyAsync(field, hbuf.data(), bytes, hipMemcpyHostToDevice, st) == hipSuccess;
        };

        auto upload_linear_from_bf16 = [&](LinearWeight& lw_out,
                                           const std::vector<uint16_t>& hbuf,
                                           int64_t N_l, int64_t K_l,
                                           bool prefer_mxfp8,
                                           const char* tag) -> bool {
            if (prefer_mxfp8 && cfg.use_mxfp8_decode && (K_l % 32 == 0)) {
                const size_t w_b = static_cast<size_t>(N_l) * static_cast<size_t>(K_l);
                const size_t s_b = static_cast<size_t>(N_l) * static_cast<size_t>(K_l / 32);
                std::vector<uint8_t> h_fp8(w_b);
                std::vector<uint8_t> h_sc(s_b);
                SafetensorsIndex::quantize_bf16_to_mxfp8(hbuf.data(), N_l, K_l, h_fp8.data(), h_sc.data());
                if (!alloc_and_track(lw_out.mxfp8_w, w_b, tag)) return false;
                if (!alloc_and_track(lw_out.mxfp8_s, s_b, tag)) return false;
                if (hipMemcpyAsync(lw_out.mxfp8_w, h_fp8.data(), w_b, hipMemcpyHostToDevice, st) != hipSuccess) return false;
                if (hipMemcpyAsync(lw_out.mxfp8_s, h_sc.data(),  s_b, hipMemcpyHostToDevice, st) != hipSuccess) return false;
                return true;
            }
            return upload_bf16_buf(lw_out.bf16, hbuf, tag);
        };

        auto maybe_merge_lora = [&](int layer_idx, LoraTarget target, LoraShardMode smode,
                                    void* base_bf16, int out_l, int in_l) {
            if (cfg.lora_merge_path.empty() || base_bf16 == nullptr) return;
            std::string merr;
            const int rc = LoraManager::merge_adapter_tensor_into_bf16_gpu(
                cfg.lora_merge_path, layer_idx, target, smode,
                tp_rank, tp_size_, base_bf16, out_l, in_l, st, &merr);
            if (rc < 0 && rank == 0) {
                std::fprintf(stderr, "[sybila][generic] WARNING: lora_merge L%d %s failed: %s\n",
                             layer_idx, lora_target_name(target), merr.c_str());
            }
        };

        bool ok = true;

        // 1. Embeddings (Stage 0)
        if (is_first) {
            std::vector<uint16_t> h_emb(static_cast<size_t>(V) * static_cast<size_t>(H));
            ok &= read_2d_slice_bf16(ckpt, pfx + "embed_tokens.weight", 0, V, 0, H,
                                     params_.fp8_block_size, h_emb.data());
            if (ok) ok &= upload_bf16_buf(rw.embed_tokens, h_emb, "embed_tokens");
        }

        // 2. Final Norm & LM Head (Last Stage)
        if (ok && is_last) {
            std::vector<uint16_t> h_fn(static_cast<size_t>(H));
            ok &= read_1d_slice_bf16(ckpt, pfx + "norm.weight", 0, H, h_fn.data());
            if (ok) ok &= upload_bf16_buf(rw.final_norm, h_fn, "final_norm");

            if (ok) {
                if (quant_lm) {
                    // Keep embed_tokens intact in BF16; quantize a compact MXFP8 copy for lm_head
                    // (frees full BF16 lm_head buffer when untied or TP>1/PP>1!).
                    const std::string src_key = tied_lm ? (pfx + "embed_tokens.weight") : lm_head_key;
                    std::vector<uint16_t> h_lm(static_cast<size_t>(vocab_local) * static_cast<size_t>(H));
                    ok &= read_2d_slice_bf16(ckpt, src_key,
                                             static_cast<int64_t>(tp_rank) * vocab_local, vocab_local,
                                             0, H, params_.fp8_block_size, h_lm.data());
                    if (ok) {
                        const size_t w_b = static_cast<size_t>(vocab_local) * static_cast<size_t>(H);
                        const size_t s_b = static_cast<size_t>(vocab_local) * static_cast<size_t>(H / 32);
                        std::vector<uint8_t> h_fp8(w_b);
                        std::vector<uint8_t> h_sc(s_b);
                        models_common::quantize_bf16_to_mxfp8_mt(h_lm.data(), vocab_local, H, h_fp8.data(), h_sc.data());
                        ok &= alloc_and_track(rw.lm_head_fp8, w_b, "lm_head_fp8");
                        ok &= alloc_and_track(rw.lm_head_scale, s_b, "lm_head_scale");
                        if (ok) {
                            ok &= (hipMemcpyAsync(rw.lm_head_fp8,   h_fp8.data(), w_b, hipMemcpyHostToDevice, st) == hipSuccess);
                            ok &= (hipMemcpyAsync(rw.lm_head_scale, h_sc.data(),  s_b, hipMemcpyHostToDevice, st) == hipSuccess);
                            if (ok) ok &= (hipStreamSynchronize(st) == hipSuccess);
                        }
                    }
                } else if (tied_lm && tp_size_ == 1 && pp_size_ == 1 && rw.embed_tokens != nullptr) {
                    rw.lm_head            = rw.embed_tokens;
                    rw.lm_head_tied_alias = true;
                } else {
                    const std::string src_key = tied_lm ? (pfx + "embed_tokens.weight") : lm_head_key;
                    std::vector<uint16_t> h_lm(static_cast<size_t>(vocab_local) * static_cast<size_t>(H));
                    ok &= read_2d_slice_bf16(ckpt, src_key,
                                             static_cast<int64_t>(tp_rank) * vocab_local, vocab_local,
                                             0, H, params_.fp8_block_size, h_lm.data());
                    if (ok) ok &= upload_bf16_buf(rw.lm_head, h_lm, "lm_head");
                }
            }
        }

        // 3. Stage-Owned Decoder Layers
        const int kv_head_start = params_.local_kv_head_start(tp_rank, tp_size_);
        for (int l = range.start; l < range.end && ok; ++l) {
            auto& lw = rw.layers[static_cast<size_t>(l)];
            const std::string lp = pfx + "layers." + std::to_string(l) + ".";
            const std::string ap = lp + "self_attn.";
            const std::string mp = lp + "mlp.";

            // Layer norms
            std::vector<uint16_t> h_n(static_cast<size_t>(H));
            ok &= read_1d_slice_bf16(ckpt, lp + "input_layernorm.weight", 0, H, h_n.data());
            if (ok) ok &= upload_bf16_buf(lw.input_layernorm, h_n, "in_ln");
            ok &= read_1d_slice_bf16(ckpt, lp + "post_attention_layernorm.weight", 0, H, h_n.data());
            if (ok) ok &= upload_bf16_buf(lw.post_attention_layernorm, h_n, "post_attn_ln");
            if (ok && params_.has_post_sublayer_norms) {
                ok &= read_1d_slice_bf16(ckpt, lp + "pre_feedforward_layernorm.weight", 0, H, h_n.data());
                if (ok) ok &= upload_bf16_buf(lw.pre_feedforward_layernorm, h_n, "pre_ffn_ln");
                ok &= read_1d_slice_bf16(ckpt, lp + "post_feedforward_layernorm.weight", 0, H, h_n.data());
                if (ok) ok &= upload_bf16_buf(lw.post_feedforward_layernorm, h_n, "post_ffn_ln");
            }
            if (!ok) break;

            // Attention QKV projection (packed [q_dim_l + kv_dim_l + kv_dim_l, H])
            {
                std::vector<uint16_t> h_qkv(static_cast<size_t>(qkv_rows) * static_cast<size_t>(H));
                DType dt_q = DType::kBF16;
                if (ckpt.has(ap + "qkv_proj.weight")) {
                    const int64_t full_q  = static_cast<int64_t>(params_.num_attention_heads) * hd;
                    const int64_t full_kv = static_cast<int64_t>(params_.num_key_value_heads) * hd;
                    ok &= read_2d_slice_bf16(ckpt, ap + "qkv_proj.weight",
                                             static_cast<int64_t>(tp_rank) * q_dim_l, q_dim_l,
                                             0, H, params_.fp8_block_size, h_qkv.data(), &dt_q);
                    ok &= read_2d_slice_bf16(ckpt, ap + "qkv_proj.weight",
                                             full_q + static_cast<int64_t>(kv_head_start) * hd, kv_dim_l,
                                             0, H, params_.fp8_block_size,
                                             h_qkv.data() + static_cast<size_t>(q_dim_l) * H);
                    ok &= read_2d_slice_bf16(ckpt, ap + "qkv_proj.weight",
                                             full_q + full_kv + static_cast<int64_t>(kv_head_start) * hd, kv_dim_l,
                                             0, H, params_.fp8_block_size,
                                             h_qkv.data() + static_cast<size_t>(q_dim_l + kv_dim_l) * H);
                } else {
                    ok &= read_2d_slice_bf16(ckpt, ap + "q_proj.weight",
                                             static_cast<int64_t>(tp_rank) * q_dim_l, q_dim_l,
                                             0, H, params_.fp8_block_size, h_qkv.data(), &dt_q);
                    ok &= read_2d_slice_bf16(ckpt, ap + "k_proj.weight",
                                             static_cast<int64_t>(kv_head_start) * hd, kv_dim_l,
                                             0, H, params_.fp8_block_size,
                                             h_qkv.data() + static_cast<size_t>(q_dim_l) * H);
                    ok &= read_2d_slice_bf16(ckpt, ap + "v_proj.weight",
                                             static_cast<int64_t>(kv_head_start) * hd, kv_dim_l,
                                             0, H, params_.fp8_block_size,
                                             h_qkv.data() + static_cast<size_t>(q_dim_l + kv_dim_l) * H);
                }
                const bool prefer_mxfp8 = (dt_q == DType::kFP8_E4M3FN) && cfg.lora_merge_path.empty();
                if (ok) ok &= upload_linear_from_bf16(lw.attn.qkv_proj, h_qkv, qkv_rows, H, prefer_mxfp8, "qkv_proj");
                if (ok && lw.attn.qkv_proj.bf16 != nullptr && !cfg.lora_merge_path.empty()) {
                    maybe_merge_lora(l, LoraTarget::kQkvProj, LoraShardMode::kColParallel,
                                     lw.attn.qkv_proj.bf16, qkv_rows, H);
                }
            }

            // Optional QKV bias
            if (ok && params_.qkv_bias) {
                std::vector<uint16_t> h_b(static_cast<size_t>(qkv_rows), 0);
                if (ckpt.has(ap + "qkv_proj.bias")) {
                    const int64_t full_q  = static_cast<int64_t>(params_.num_attention_heads) * hd;
                    const int64_t full_kv = static_cast<int64_t>(params_.num_key_value_heads) * hd;
                    ok &= read_1d_slice_bf16(ckpt, ap + "qkv_proj.bias",
                                             static_cast<int64_t>(tp_rank) * q_dim_l, q_dim_l, h_b.data());
                    ok &= read_1d_slice_bf16(ckpt, ap + "qkv_proj.bias",
                                             full_q + static_cast<int64_t>(kv_head_start) * hd, kv_dim_l,
                                             h_b.data() + q_dim_l);
                    ok &= read_1d_slice_bf16(ckpt, ap + "qkv_proj.bias",
                                             full_q + full_kv + static_cast<int64_t>(kv_head_start) * hd, kv_dim_l,
                                             h_b.data() + q_dim_l + kv_dim_l);
                } else {
                    ok &= read_1d_slice_bf16(ckpt, ap + "q_proj.bias",
                                             static_cast<int64_t>(tp_rank) * q_dim_l, q_dim_l, h_b.data());
                    ok &= read_1d_slice_bf16(ckpt, ap + "k_proj.bias",
                                             static_cast<int64_t>(kv_head_start) * hd, kv_dim_l,
                                             h_b.data() + q_dim_l);
                    ok &= read_1d_slice_bf16(ckpt, ap + "v_proj.bias",
                                             static_cast<int64_t>(kv_head_start) * hd, kv_dim_l,
                                             h_b.data() + q_dim_l + kv_dim_l);
                }
                if (ok) ok &= upload_bf16_buf(lw.attn.qkv_bias, h_b, "qkv_bias");
            }

            // Optional QK-Norm
            if (ok && params_.use_qk_norm) {
                std::vector<uint16_t> h_qn(static_cast<size_t>(hd));
                std::vector<uint16_t> h_kn(static_cast<size_t>(hd));
                ok &= read_1d_slice_bf16(ckpt, ap + "q_norm.weight", 0, hd, h_qn.data());
                ok &= read_1d_slice_bf16(ckpt, ap + "k_norm.weight", 0, hd, h_kn.data());
                if (ok) {
                    ok &= upload_bf16_buf(lw.attn.q_norm, h_qn, "q_norm");
                    ok &= upload_bf16_buf(lw.attn.k_norm, h_kn, "k_norm");
                }
            }

            // Attention O projection (row-parallel: [H, q_dim_l])
            if (ok) {
                std::vector<uint16_t> h_o(static_cast<size_t>(H) * static_cast<size_t>(q_dim_l));
                DType dt_o = DType::kBF16;
                ok &= read_2d_slice_bf16(ckpt, ap + "o_proj.weight",
                                         0, H, static_cast<int64_t>(tp_rank) * q_dim_l, q_dim_l,
                                         params_.fp8_block_size, h_o.data(), &dt_o);
                const bool prefer_mxfp8 = (dt_o == DType::kFP8_E4M3FN) && cfg.lora_merge_path.empty();
                if (ok) ok &= upload_linear_from_bf16(lw.attn.o_proj, h_o, H, q_dim_l, prefer_mxfp8, "o_proj");
                if (ok && !cfg.lora_merge_path.empty()) {
                    (void)models_common::merge_packed_qkv_o_lora_bf16(
                        cfg.lora_merge_path, l, tp_rank, tp_size_, params_.num_key_value_heads,
                        lw.attn.qkv_proj.bf16, q_dim_l, kv_dim_l, H,
                        lw.attn.o_proj.bf16, q_dim_l, st);
                }
            }
            if (ok && params_.o_proj_bias && ckpt.has(ap + "o_proj.bias")) {
                std::vector<uint16_t> h_ob(static_cast<size_t>(H));
                ok &= read_1d_slice_bf16(ckpt, ap + "o_proj.bias", 0, H, h_ob.data());
                if (ok) ok &= upload_bf16_buf(lw.attn.o_bias, h_ob, "o_bias");
            }

            if (!ok) break;

            // FFN or MoE
            lw.is_moe = params_.is_moe_layer(l);
            if (!lw.is_moe) {
                // Dense SwiGLU / GeGLU
                std::vector<uint16_t> h_gu(static_cast<size_t>(2 * dense_inter_l) * static_cast<size_t>(H));
                DType dt_g = DType::kBF16;
                if (ckpt.has(mp + "gate_up_proj.weight")) {
                    const int64_t full_i = params_.intermediate_size;
                    ok &= read_2d_slice_bf16(ckpt, mp + "gate_up_proj.weight",
                                             static_cast<int64_t>(tp_rank) * dense_inter_l, dense_inter_l,
                                             0, H, params_.fp8_block_size, h_gu.data(), &dt_g);
                    ok &= read_2d_slice_bf16(ckpt, mp + "gate_up_proj.weight",
                                             full_i + static_cast<int64_t>(tp_rank) * dense_inter_l, dense_inter_l,
                                             0, H, params_.fp8_block_size,
                                             h_gu.data() + static_cast<size_t>(dense_inter_l) * H);
                } else {
                    ok &= read_2d_slice_bf16(ckpt, mp + "gate_proj.weight",
                                             static_cast<int64_t>(tp_rank) * dense_inter_l, dense_inter_l,
                                             0, H, params_.fp8_block_size, h_gu.data(), &dt_g);
                    ok &= read_2d_slice_bf16(ckpt, mp + "up_proj.weight",
                                             static_cast<int64_t>(tp_rank) * dense_inter_l, dense_inter_l,
                                             0, H, params_.fp8_block_size,
                                             h_gu.data() + static_cast<size_t>(dense_inter_l) * H);
                }
                const bool prefer_mxfp8_gu = (dt_g == DType::kFP8_E4M3FN) && cfg.lora_merge_path.empty();
                if (ok) ok &= upload_linear_from_bf16(lw.dense.gate_up_proj, h_gu, 2 * dense_inter_l, H,
                                                      prefer_mxfp8_gu, "gate_up_proj");
                if (ok && lw.dense.gate_up_proj.bf16 != nullptr && !cfg.lora_merge_path.empty()) {
                    maybe_merge_lora(l, LoraTarget::kGateUpProj, LoraShardMode::kColParallel,
                                     lw.dense.gate_up_proj.bf16, 2 * dense_inter_l, H);
                }

                if (ok) {
                    std::vector<uint16_t> h_dn(static_cast<size_t>(H) * static_cast<size_t>(dense_inter_l));
                    DType dt_d = DType::kBF16;
                    ok &= read_2d_slice_bf16(ckpt, mp + "down_proj.weight",
                                             0, H, static_cast<int64_t>(tp_rank) * dense_inter_l, dense_inter_l,
                                             params_.fp8_block_size, h_dn.data(), &dt_d);
                    const bool prefer_mxfp8_dn = (dt_d == DType::kFP8_E4M3FN) && cfg.lora_merge_path.empty();
                    if (ok) ok &= upload_linear_from_bf16(lw.dense.down_proj, h_dn, H, dense_inter_l,
                                                          prefer_mxfp8_dn, "down_proj");
                    if (ok && !cfg.lora_merge_path.empty()) {
                        (void)models_common::merge_packed_gate_up_down_lora_bf16(
                            cfg.lora_merge_path, l, tp_rank, tp_size_,
                            lw.dense.gate_up_proj.bf16, dense_inter_l, H,
                            lw.dense.down_proj.bf16, st);
                    }
                }
            } else {
                // MoE Layer (TP or EP, BF16 / FP8 Block-128 / MXFP4)
                const int E = params_.num_local_experts;
                const ExpertRange er = ep_expert_range(E, ep_active ? ep_size_ : 1, tp_rank);
                const int local_e    = er.count;
                const int moe_inter  = params_.moe_intermediate_size;
                const int inter_l    = ep_active ? moe_inter : (moe_inter / tp_size_);
                const int inter_off  = ep_active ? 0 : (tp_rank * inter_l);

                // Router gate + optional router bias
                const std::string gate_key = ckpt.has(mp + "gate.weight")
                    ? (mp + "gate.weight")
                    : (lp + "block_sparse_moe.gate.weight");
                {
                    std::vector<uint16_t> h_rg(static_cast<size_t>(E) * static_cast<size_t>(H));
                    ok &= read_2d_slice_bf16(ckpt, gate_key, 0, E, 0, H, params_.fp8_block_size, h_rg.data());
                    if (ok) ok &= upload_bf16_buf(lw.moe.gate_w, h_rg, "moe_gate");
                }
                const std::string rb_key = ckpt.has(mp + "gate.e_score_correction_bias")
                    ? (mp + "gate.e_score_correction_bias")
                    : (ckpt.has(mp + "gate.bias") ? (mp + "gate.bias") : "");
                if (ok && !rb_key.empty()) {
                    std::vector<float> h_rb;
                    if (read_1d_f32(ckpt, rb_key, E, h_rb)) {
                        ok &= upload_f32_buf(lw.moe.router_bias, h_rb, "moe_rbias");
                    }
                }

                const MoeExpertLayout lay = detect_moe_expert_layout(ckpt, lp, H);
                if (!lay.found) {
                    ok = false;
                    break;
                }
                lw.moe.quant = lay.quant;

                if (ok && lay.quant == GenericWeightQuantKind::kFP8Block128 && !lay.is_fused3d) {
                    const int h_sc   = (H + kFp8BlockSize - 1) / kFp8BlockSize;
                    const int n_sc_l = (inter_l + kFp8BlockSize - 1) / kFp8BlockSize;
                    const size_t w13_b = static_cast<size_t>(local_e) * static_cast<size_t>(2 * inter_l) * static_cast<size_t>(H);
                    const size_t s13_b = static_cast<size_t>(local_e) * static_cast<size_t>(2 * n_sc_l) * static_cast<size_t>(h_sc) * sizeof(float);
                    const size_t w2_b  = static_cast<size_t>(local_e) * static_cast<size_t>(H) * static_cast<size_t>(inter_l);
                    const size_t s2_b  = static_cast<size_t>(local_e) * static_cast<size_t>(h_sc) * static_cast<size_t>(n_sc_l) * sizeof(float);

                    std::vector<uint8_t> h_w13(w13_b);
                    std::vector<float>   h_s13(s13_b / sizeof(float), 1.0f);
                    std::vector<uint8_t> h_w2(w2_b);
                    std::vector<float>   h_s2(s2_b / sizeof(float), 1.0f);

                    const int sc_off = inter_off / kFp8BlockSize;
                    for (int le = 0; le < local_e && ok; ++le) {
                        const int ge = er.start + le;
                        const std::string ep = lay.is_block_sparse
                            ? (lp + "block_sparse_moe.experts." + std::to_string(ge) + ".")
                            : (mp + "experts." + std::to_string(ge) + ".");
                        const std::string gp = ep + (lay.is_block_sparse ? "w1." : "gate_proj.");
                        const std::string up = ep + (lay.is_block_sparse ? "w3." : "up_proj.");
                        const std::string dp = ep + (lay.is_block_sparse ? "w2." : "down_proj.");

                        uint8_t* dst_g = h_w13.data() + static_cast<size_t>(le) * (2 * inter_l) * H;
                        uint8_t* dst_u = dst_g + static_cast<size_t>(inter_l) * H;
                        ok &= ckpt.read_slice(gp + lay.gate_key_suffix,
                                              static_cast<uint64_t>(inter_off) * H,
                                              static_cast<uint64_t>(inter_l) * H, dst_g);
                        ok &= ckpt.read_slice(up + lay.gate_key_suffix,
                                              static_cast<uint64_t>(inter_off) * H,
                                              static_cast<uint64_t>(inter_l) * H, dst_u);

                        auto load_s13 = [&](const std::string& skey, float* dst_s) -> bool {
                            const SafetensorEntry* se = ckpt.find(skey);
                            if (!se) return false;
                            std::vector<uint8_t> sr;
                            if (!ckpt.read_tensor_host(skey, sr)) return false;
                            std::vector<float> sf(static_cast<size_t>(se->numel()));
                            convert_raw_to_f32_cpu(sr.data(), se->dtype, sf.data(), sf.size());
                            const int full_ns = (se->shape.size() >= 2) ? static_cast<int>(se->shape[0]) : 1;
                            const int full_ks = (se->shape.size() >= 2) ? static_cast<int>(se->shape[1]) : 1;
                            for (int nb = 0; nb < n_sc_l; ++nb) {
                                const int sn = std::min(sc_off + nb, full_ns - 1);
                                for (int kb = 0; kb < h_sc; ++kb) {
                                    const int sk = std::min(kb, full_ks - 1);
                                    dst_s[nb * h_sc + kb] = sf[static_cast<size_t>(sn) * full_ks + sk];
                                }
                            }
                            return true;
                        };
                        float* ds_g = h_s13.data() + static_cast<size_t>(le) * (2 * n_sc_l) * h_sc;
                        float* ds_u = ds_g + static_cast<size_t>(n_sc_l) * h_sc;
                        ok &= load_s13(gp + lay.scale_key_suffix, ds_g);
                        ok &= load_s13(up + lay.scale_key_suffix, ds_u);

                        // W2 [H, moe_inter] -> col-slice [inter_off .. inter_off + inter_l)
                        std::vector<uint8_t> d_raw(static_cast<size_t>(H) * static_cast<size_t>(moe_inter));
                        ok &= ckpt.read_slice(dp + lay.gate_key_suffix, 0, d_raw.size(), d_raw.data());
                        if (ok) {
                            uint8_t* dst_d = h_w2.data() + static_cast<size_t>(le) * H * inter_l;
                            for (int r = 0; r < H; ++r) {
                                std::memcpy(dst_d + static_cast<size_t>(r) * inter_l,
                                            d_raw.data() + static_cast<size_t>(r) * moe_inter + inter_off,
                                            static_cast<size_t>(inter_l));
                            }
                        }
                        if (ok) {
                            const std::string ds_key = dp + lay.scale_key_suffix;
                            const SafetensorEntry* se = ckpt.find(ds_key);
                            std::vector<uint8_t> sr;
                            if (!se || !ckpt.read_tensor_host(ds_key, sr)) { ok = false; break; }
                            std::vector<float> sf(static_cast<size_t>(se->numel()));
                            convert_raw_to_f32_cpu(sr.data(), se->dtype, sf.data(), sf.size());
                            const int full_hs = (se->shape.size() >= 2) ? static_cast<int>(se->shape[0]) : 1;
                            const int full_ns = (se->shape.size() >= 2) ? static_cast<int>(se->shape[1]) : 1;
                            float* ds_2 = h_s2.data() + static_cast<size_t>(le) * h_sc * n_sc_l;
                            for (int hb = 0; hb < h_sc; ++hb) {
                                const int sh = std::min(hb, full_hs - 1);
                                for (int nb = 0; nb < n_sc_l; ++nb) {
                                    const int sn = std::min(sc_off + nb, full_ns - 1);
                                    ds_2[hb * n_sc_l + nb] = sf[static_cast<size_t>(sh) * full_ns + sn];
                                }
                            }
                        }
                    }

                    if (ok) {
                        ok &= alloc_and_track(lw.moe.w13_fp8, w13_b, "moe_w13_fp8");
                        ok &= alloc_and_track(lw.moe.s13_f32, s13_b, "moe_s13_f32");
                        ok &= alloc_and_track(lw.moe.w2_fp8,  w2_b,  "moe_w2_fp8");
                        ok &= alloc_and_track(lw.moe.s2_f32,  s2_b,  "moe_s2_f32");
                    }
                    if (ok) {
                        ok &= (hipMemcpyAsync(lw.moe.w13_fp8, h_w13.data(), w13_b, hipMemcpyHostToDevice, st) == hipSuccess);
                        ok &= (hipMemcpyAsync(lw.moe.s13_f32, h_s13.data(), s13_b, hipMemcpyHostToDevice, st) == hipSuccess);
                        ok &= (hipMemcpyAsync(lw.moe.w2_fp8,  h_w2.data(),  w2_b,  hipMemcpyHostToDevice, st) == hipSuccess);
                        ok &= (hipMemcpyAsync(lw.moe.s2_f32,  h_s2.data(),  s2_b,  hipMemcpyHostToDevice, st) == hipSuccess);
                    }
                } else if (ok && lay.quant == GenericWeightQuantKind::kMXFP4 && !lay.is_fused3d) {
                    if ((H % 32 != 0) || (inter_l % 32 != 0)) {
                        std::fprintf(stderr, "[sybila][generic] ERROR: MXFP4 requires H & inter_l multiples of 32\n");
                        ok = false;
                    } else {
                        const size_t w13_b = static_cast<size_t>(local_e) * static_cast<size_t>(2 * inter_l) * static_cast<size_t>(H / 2);
                        const size_t s13_b = static_cast<size_t>(local_e) * static_cast<size_t>(2 * inter_l) * static_cast<size_t>(H / 32);
                        const size_t w2_b  = static_cast<size_t>(local_e) * static_cast<size_t>(H) * static_cast<size_t>(inter_l / 2);
                        const size_t s2_b  = static_cast<size_t>(local_e) * static_cast<size_t>(H) * static_cast<size_t>(inter_l / 32);

                        std::vector<uint8_t> h_w13(w13_b), h_s13(s13_b), h_w2(w2_b), h_s2(s2_b);
                        for (int le = 0; le < local_e && ok; ++le) {
                            const int ge = er.start + le;
                            const std::string ep = lay.is_block_sparse
                                ? (lp + "block_sparse_moe.experts." + std::to_string(ge) + ".")
                                : (mp + "experts." + std::to_string(ge) + ".");
                            const std::string gp = ep + (lay.is_block_sparse ? "w1." : "gate_proj.");
                            const std::string up = ep + (lay.is_block_sparse ? "w3." : "up_proj.");
                            const std::string dp = ep + (lay.is_block_sparse ? "w2." : "down_proj.");

                            uint8_t* dw_g = h_w13.data() + static_cast<size_t>(le) * (2 * inter_l) * (H / 2);
                            uint8_t* dw_u = dw_g + static_cast<size_t>(inter_l) * (H / 2);
                            uint8_t* ds_g = h_s13.data() + static_cast<size_t>(le) * (2 * inter_l) * (H / 32);
                            uint8_t* ds_u = ds_g + static_cast<size_t>(inter_l) * (H / 32);

                            ok &= ckpt.read_slice(gp + lay.gate_key_suffix,
                                                  static_cast<uint64_t>(inter_off) * (H / 2),
                                                  static_cast<uint64_t>(inter_l) * (H / 2), dw_g);
                            ok &= ckpt.read_slice(up + lay.gate_key_suffix,
                                                  static_cast<uint64_t>(inter_off) * (H / 2),
                                                  static_cast<uint64_t>(inter_l) * (H / 2), dw_u);
                            ok &= ckpt.read_slice(gp + lay.scale_key_suffix,
                                                  static_cast<uint64_t>(inter_off) * (H / 32),
                                                  static_cast<uint64_t>(inter_l) * (H / 32), ds_g);
                            ok &= ckpt.read_slice(up + lay.scale_key_suffix,
                                                  static_cast<uint64_t>(inter_off) * (H / 32),
                                                  static_cast<uint64_t>(inter_l) * (H / 32), ds_u);

                            std::vector<uint8_t> d_wraw(static_cast<size_t>(H) * static_cast<size_t>(moe_inter / 2));
                            std::vector<uint8_t> d_sraw(static_cast<size_t>(H) * static_cast<size_t>(moe_inter / 32));
                            ok &= ckpt.read_slice(dp + lay.gate_key_suffix,  0, d_wraw.size(), d_wraw.data());
                            ok &= ckpt.read_slice(dp + lay.scale_key_suffix, 0, d_sraw.size(), d_sraw.data());
                            if (ok) {
                                uint8_t* dw_2 = h_w2.data() + static_cast<size_t>(le) * H * (inter_l / 2);
                                uint8_t* ds_2 = h_s2.data() + static_cast<size_t>(le) * H * (inter_l / 32);
                                for (int r = 0; r < H; ++r) {
                                    std::memcpy(dw_2 + static_cast<size_t>(r) * (inter_l / 2),
                                                d_wraw.data() + static_cast<size_t>(r) * (moe_inter / 2) + (inter_off / 2),
                                                static_cast<size_t>(inter_l / 2));
                                    std::memcpy(ds_2 + static_cast<size_t>(r) * (inter_l / 32),
                                                d_sraw.data() + static_cast<size_t>(r) * (moe_inter / 32) + (inter_off / 32),
                                                static_cast<size_t>(inter_l / 32));
                                }
                            }
                        }

                        if (ok) {
                            ok &= alloc_and_track(lw.moe.w13_mxfp4, w13_b, "moe_w13_fp4");
                            ok &= alloc_and_track(lw.moe.s13_mxfp4, s13_b, "moe_s13_fp4");
                            ok &= alloc_and_track(lw.moe.w2_mxfp4,  w2_b,  "moe_w2_fp4");
                            ok &= alloc_and_track(lw.moe.s2_mxfp4,  s2_b,  "moe_s2_fp4");
                        }
                        if (ok) {
                            ok &= (hipMemcpyAsync(lw.moe.w13_mxfp4, h_w13.data(), w13_b, hipMemcpyHostToDevice, st) == hipSuccess);
                            ok &= (hipMemcpyAsync(lw.moe.s13_mxfp4, h_s13.data(), s13_b, hipMemcpyHostToDevice, st) == hipSuccess);
                            ok &= (hipMemcpyAsync(lw.moe.w2_mxfp4,  h_w2.data(),  w2_b,  hipMemcpyHostToDevice, st) == hipSuccess);
                            ok &= (hipMemcpyAsync(lw.moe.s2_mxfp4,  h_s2.data(),  s2_b,  hipMemcpyHostToDevice, st) == hipSuccess);
                        }
                    }
                } else if (ok) {
                    // BF16 routed experts (per-expert OR fused 3D tensor; FP16/FP32 promoted cleanly)
                    lw.moe.quant = GenericWeightQuantKind::kBF16;
                    std::vector<uint16_t> h_w13(static_cast<size_t>(local_e) * static_cast<size_t>(2 * inter_l) * static_cast<size_t>(H));
                    std::vector<uint16_t> h_w2(static_cast<size_t>(local_e) * static_cast<size_t>(H) * static_cast<size_t>(inter_l));

                    if (lay.is_fused3d) {
                        const std::string guk = mp + "experts.gate_up_proj";
                        const std::string dnk = mp + "experts.down_proj";
                        const SafetensorEntry* gue = ckpt.find(guk);
                        const SafetensorEntry* dne = ckpt.find(dnk);
                        if (!gue || !dne || gue->shape.size() != 3 || dne->shape.size() != 3) {
                            ok = false;
                        } else {
                            const size_t gu_eb = dtype_elem_bytes(gue->dtype);
                            const size_t dn_eb = dtype_elem_bytes(dne->dtype);
                            const bool gu_row_major = (gue->shape[1] == 2 * moe_inter && gue->shape[2] == H);
                            const bool dn_row_major = (dne->shape[1] == H && dne->shape[2] == moe_inter);
                            const size_t gu_exp_elems = static_cast<size_t>(gue->shape[1]) * static_cast<size_t>(gue->shape[2]);
                            const size_t dn_exp_elems = static_cast<size_t>(dne->shape[1]) * static_cast<size_t>(dne->shape[2]);
                            std::vector<uint8_t> gu_raw(gu_exp_elems * gu_eb);
                            std::vector<uint8_t> dn_raw(dn_exp_elems * dn_eb);
                            std::vector<uint16_t> gu_bf(gu_exp_elems), dn_bf(dn_exp_elems);

                            for (int le = 0; le < local_e && ok; ++le) {
                                const int ge = er.start + le;
                                ok &= ckpt.read_slice(guk, static_cast<uint64_t>(ge) * gu_raw.size(), gu_raw.size(), gu_raw.data());
                                ok &= ckpt.read_slice(dnk, static_cast<uint64_t>(ge) * dn_raw.size(), dn_raw.size(), dn_raw.data());
                                if (!ok) break;
                                convert_raw_to_bf16_cpu(gu_raw.data(), gue->dtype, gu_bf.data(), gu_exp_elems);
                                convert_raw_to_bf16_cpu(dn_raw.data(), dne->dtype, dn_bf.data(), dn_exp_elems);

                                uint16_t* dst_g = h_w13.data() + static_cast<size_t>(le) * (2 * inter_l) * H;
                                uint16_t* dst_u = dst_g + static_cast<size_t>(inter_l) * H;
                                if (gu_row_major) {
                                    std::memcpy(dst_g, gu_bf.data() + static_cast<size_t>(inter_off) * H,
                                                static_cast<size_t>(inter_l) * H * 2);
                                    std::memcpy(dst_u, gu_bf.data() + static_cast<size_t>(moe_inter + inter_off) * H,
                                                static_cast<size_t>(inter_l) * H * 2);
                                } else {
                                    // [H, 2*moe_inter] -> transpose to [2*inter_l, H]
                                    for (int r = 0; r < inter_l; ++r) {
                                        for (int k = 0; k < H; ++k) {
                                            dst_g[static_cast<size_t>(r) * H + k] =
                                                gu_bf[static_cast<size_t>(k) * (2 * moe_inter) + (inter_off + r)];
                                            dst_u[static_cast<size_t>(r) * H + k] =
                                                gu_bf[static_cast<size_t>(k) * (2 * moe_inter) + (moe_inter + inter_off + r)];
                                        }
                                    }
                                }

                                uint16_t* dst_d = h_w2.data() + static_cast<size_t>(le) * H * inter_l;
                                if (dn_row_major) {
                                    for (int r = 0; r < H; ++r) {
                                        std::memcpy(dst_d + static_cast<size_t>(r) * inter_l,
                                                    dn_bf.data() + static_cast<size_t>(r) * moe_inter + inter_off,
                                                    static_cast<size_t>(inter_l) * 2);
                                    }
                                } else {
                                    // [moe_inter, H] -> transpose to [H, inter_l]
                                    for (int r = 0; r < H; ++r) {
                                        for (int k = 0; k < inter_l; ++k) {
                                            dst_d[static_cast<size_t>(r) * inter_l + k] =
                                                dn_bf[static_cast<size_t>(inter_off + k) * H + r];
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        for (int le = 0; le < local_e && ok; ++le) {
                            const int ge = er.start + le;
                            const std::string ep = lay.is_block_sparse
                                ? (lp + "block_sparse_moe.experts." + std::to_string(ge) + ".")
                                : (mp + "experts." + std::to_string(ge) + ".");
                            const std::string gn = ep + (lay.is_block_sparse ? "w1.weight" : "gate_proj.weight");
                            const std::string un = ep + (lay.is_block_sparse ? "w3.weight" : "up_proj.weight");
                            const std::string dn = ep + (lay.is_block_sparse ? "w2.weight" : "down_proj.weight");

                            uint16_t* dst_g = h_w13.data() + static_cast<size_t>(le) * (2 * inter_l) * H;
                            uint16_t* dst_u = dst_g + static_cast<size_t>(inter_l) * H;
                            uint16_t* dst_d = h_w2.data() + static_cast<size_t>(le) * H * inter_l;

                            ok &= read_2d_slice_bf16(ckpt, gn, inter_off, inter_l, 0, H, params_.fp8_block_size, dst_g);
                            ok &= read_2d_slice_bf16(ckpt, un, inter_off, inter_l, 0, H, params_.fp8_block_size, dst_u);
                            ok &= read_2d_slice_bf16(ckpt, dn, 0, H, inter_off, inter_l, params_.fp8_block_size, dst_d);
                        }
                    }

                    if (ok) {
                        ok &= upload_bf16_buf(lw.moe.w13_bf16, h_w13, "moe_w13_bf16");
                        ok &= upload_bf16_buf(lw.moe.w2_bf16,  h_w2,  "moe_w2_bf16");
                    }
                }

                // Optional Shared Expert
                if (ok && shared_inter_l > 0) {
                    const std::string sp = ckpt.has(mp + "shared_expert.gate_proj.weight")
                        ? (mp + "shared_expert.")
                        : (ckpt.has(mp + "shared_experts.gate_proj.weight")
                           ? (mp + "shared_experts.")
                           : "");
                    if (!sp.empty()) {
                        lw.moe.has_shared = true;
                        std::vector<uint16_t> h_sgu(static_cast<size_t>(2 * shared_inter_l) * static_cast<size_t>(H));
                        DType dt_sg = DType::kBF16;
                        ok &= read_2d_slice_bf16(ckpt, sp + "gate_proj.weight",
                                                 static_cast<int64_t>(tp_rank) * shared_inter_l, shared_inter_l,
                                                 0, H, params_.fp8_block_size, h_sgu.data(), &dt_sg);
                        ok &= read_2d_slice_bf16(ckpt, sp + "up_proj.weight",
                                                 static_cast<int64_t>(tp_rank) * shared_inter_l, shared_inter_l,
                                                 0, H, params_.fp8_block_size,
                                                 h_sgu.data() + static_cast<size_t>(shared_inter_l) * H);
                        if (ok) ok &= upload_linear_from_bf16(lw.moe.shared_gu, h_sgu, 2 * shared_inter_l, H,
                                                              dt_sg == DType::kFP8_E4M3FN, "shared_gu");

                        if (ok) {
                            std::vector<uint16_t> h_sdn(static_cast<size_t>(H) * static_cast<size_t>(shared_inter_l));
                            DType dt_sd = DType::kBF16;
                            ok &= read_2d_slice_bf16(ckpt, sp + "down_proj.weight",
                                                     0, H, static_cast<int64_t>(tp_rank) * shared_inter_l, shared_inter_l,
                                                     params_.fp8_block_size, h_sdn.data(), &dt_sd);
                            if (ok) ok &= upload_linear_from_bf16(lw.moe.shared_dn, h_sdn, H, shared_inter_l,
                                                                  dt_sd == DType::kFP8_E4M3FN, "shared_dn");
                        }

                        if (ok && ckpt.has(mp + "shared_expert_gate.weight")) {
                            std::vector<uint16_t> h_sgw(static_cast<size_t>(H));
                            ok &= read_1d_slice_bf16(ckpt, mp + "shared_expert_gate.weight", 0, H, h_sgw.data());
                            if (ok) ok &= upload_bf16_buf(lw.moe.shared_gate, h_sgw, "shared_gate");
                        }
                    }
                }
            }
        }

        if (ok && hipStreamSynchronize(st) != hipSuccess) ok = false;
        if (!ok) ok_all.store(false, std::memory_order_release);
    });

    if (!ok_all.load()) {
        free_weights(ctx);
        return false;
    }

    weights_loaded_        = true;
    sleep_mgr_.sleep_level = 0;
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "[sybila][generic] Loaded %s (%dL, H=%d, Q=%d/KV=%d/HD=%d, %s, PP=%d TP=%d EP=%d, lm_head=%s) in %.2fs\n",
                 generic_subfamily_name(params_.subfamily),
                 num_layers_, hidden_size_,
                 params_.num_attention_heads, params_.num_key_value_heads, params_.head_dim,
                 params_.is_moe ? "MoE" : "Dense",
                 pp_size_, tp_size_, ep_size_, quant_lm ? "mxfp8" : "bf16", dt);
    return true;
}

// ============================================================================
// State Pools & Arch Scratch Arena
// ============================================================================

void GenericTransformerArch::ensure_arch_scratch(GpuContext& ctx, int rank) {
    auto& ar = arch_arena_[rank];
    if (ar.carved) return;

    auto& ca = ctx.arena[rank];
    const int tp = std::max(ctx.tp_size, 1);
    const bool ep_active = (ep_size_ > 1 && ep_size_ == tp);
    const size_t T    = static_cast<size_t>(std::max(ca.max_toks, 64));
    const size_t TD   = static_cast<size_t>(std::max(ca.max_dec_toks, 64));
    const size_t H    = static_cast<size_t>(std::max(hidden_size_, 64));
    const size_t QHL  = static_cast<size_t>(params_.local_q_heads(tp));
    const size_t HD   = static_cast<size_t>(std::max(params_.head_dim, 64));
    const size_t QKVR = static_cast<size_t>(params_.local_qkv_rows(tp));
    const size_t split_slots = compute_split_slots(ca.max_toks, ca.max_dec_toks);
    const int dev_id = (rank >= 0 && static_cast<size_t>(rank) < ctx.cfg.device_ids.size())
        ? ctx.cfg.device_ids[static_cast<size_t>(rank)] : -1;
    (void)get_cached_cu_count(dev_id);

    const size_t dense_il = static_cast<size_t>(
        (params_.intermediate_size > 0) ? std::max(1, (params_.intermediate_size + tp - 1) / tp) : 0);
    const size_t sh_il = static_cast<size_t>(
        (params_.shared_expert_intermediate_size > 0) ? std::max(1, (params_.shared_expert_intermediate_size + tp - 1) / tp) : 0);
    const size_t max_ffn_il = std::max(dense_il, sh_il);

    const size_t moe_il = params_.is_moe
        ? static_cast<size_t>(ep_active
            ? std::max(params_.moe_intermediate_size, 1)
            : std::max(1, (params_.moe_intermediate_size + tp - 1) / tp))
        : 0ULL;
    const size_t topk = params_.is_moe ? static_cast<size_t>(std::max(params_.num_experts_per_tok, 1)) : 0ULL;
    const size_t nexp = params_.is_moe ? static_cast<size_t>(std::max(params_.num_local_experts, 1)) : 0ULL;
    const size_t max_tiles = params_.is_moe
        ? std::max<size_t>((T * topk + static_cast<size_t>(31)) / static_cast<size_t>(32) + nexp,
                           TD * topk + nexp)
        : 0ULL;

    const int max_pos = std::max(ctx.cfg.max_seq_len + 256, 32768);
    const size_t rope_elems = (params_.rotary_dim > 0)
        ? (static_cast<size_t>(max_pos) * static_cast<size_t>(params_.rotary_dim))
        : 0ULL;

    models_common::BumpArenaCarver carver(ca.arch_scratch, 256);

    carver.carve(ar.h_cur,        T * H * 2);
    carver.carve(ar.h_norm,       T * H * 2);
    carver.carve(ar.sublayer_out, T * H * 2);
    carver.carve(ar.ar_out,       T * H * 2);
    carver.carve(ar.attn_qkv,     T * QKVR * 2);
    carver.carve(ar.attn_q,       T * QHL * HD * 2);
    carver.carve(ar.attn_out,     T * QHL * HD * 2);
    carver.carve(ar.attn_split_m, split_slots * QHL * sizeof(float));
    carver.carve(ar.attn_split_l, split_slots * QHL * sizeof(float));
    carver.carve(ar.attn_split_o, split_slots * QHL * HD * sizeof(float));

    if (max_ffn_il > 0) {
        carver.carve(ar.ffn_gate_up, T * 2 * max_ffn_il * 2);
        carver.carve(ar.ffn_inter,   T * max_ffn_il * 2);
    }
    if (params_.is_moe) {
        carver.carve(ar.moe_out_f32, T * H * sizeof(float));
        if (sh_il > 0) carver.carve(ar.shared_out, T * H * 2);
        carver.carve(ar.topk_ids,          T * topk * sizeof(int32_t));
        carver.carve(ar.ep_local_topk_ids, T * topk * sizeof(int32_t));
        carver.carve(ar.topk_weights,      T * topk * sizeof(float));
        carver.carve(ar.moe_inter,         T * topk * moe_il * 2);
        carver.carve(ar.moe_exp_cnt,       nexp * sizeof(int32_t));
        carver.carve(ar.moe_exp_off,       (nexp + 1) * sizeof(int32_t));
        carver.carve(ar.moe_sorted,        T * topk * sizeof(int32_t));
        carver.carve(ar.moe_tile_exp,      max_tiles * sizeof(int32_t));
        carver.carve(ar.moe_tile_st,       max_tiles * sizeof(int32_t));
        carver.carve(ar.moe_tile_cnt,      max_tiles * sizeof(int32_t));
        carver.carve(ar.moe_num_tiles,     sizeof(int32_t));
    }
    if (rope_elems > 0) {
        carver.carve(ar.cos_sin_global, rope_elems * sizeof(float));
        if (params_.has_dual_rope_tables()) {
            carver.carve(ar.cos_sin_local, rope_elems * sizeof(float));
        }
    }

    ar.max_pos         = max_pos;
    ar.carved          = true;
    final_h_ptr_[rank] = ar.h_cur;
}

bool GenericTransformerArch::alloc_state_pools(
    GpuContext& ctx,
    int max_reqs,
    int max_blocks,
    int max_blocks_per_req,
    int prefix_cache_slots)
{
    const EngineConfig& cfg = ctx.cfg;
    const int tp  = std::max(ctx.tp_size, 1);
    const int pp  = std::max(ctx.pp_size, 1);
    const int kvh = params_.local_kv_heads(tp);
    const bool kv_fp8 = cfg.kv_quant;
    const size_t row_b = static_cast<size_t>(std_kv_row_bytes(params_.head_dim, kv_fp8));
    const size_t blk_b = static_cast<size_t>(kvh) * static_cast<size_t>(kKvBlockSize) * row_b;

    const int max_pos = std::max(cfg.max_seq_len + 256, 32768);
    std::vector<float> h_cos_sin_global;
    std::vector<float> h_cos_sin_local;
    if (params_.rotary_dim > 0) {
        params_.build_rope_cos_sin_table(max_pos, /*local_rope=*/false, h_cos_sin_global);
        if (params_.has_dual_rope_tables()) {
            params_.build_rope_cos_sin_table(max_pos, /*local_rope=*/true, h_cos_sin_local);
        }
    }

    std::atomic<bool> ok_all{true};
    ctx.parallel_for_ranks([&](int rank) {
        const int stage = ctx.stage_of(rank);
        const StageLayerRange range = layer_range_for_stage(num_layers_, pp, stage);

        (void)hipSetDevice(cfg.device_ids[static_cast<size_t>(rank)]);
        hipStream_t s = ctx.main_streams[rank];
        ensure_arch_scratch(ctx, rank);

        bool ok = true;
        auto& st = states_[rank];
        st = RankStatePools{};
        st.max_reqs           = max_reqs;
        st.max_blocks         = max_blocks;
        st.max_blocks_per_req = max_blocks_per_req;
        st.prefix_cache_slots = prefix_cache_slots;
        st.num_layers         = num_layers_;
        st.kv_heads_local     = kvh;
        st.kv_fp8             = kv_fp8;
        st.kv_block_bytes     = blk_b;
        st.k_cache.assign(static_cast<size_t>(num_layers_), nullptr);
        st.v_cache.assign(static_cast<size_t>(num_layers_), nullptr);

        if (!h_cos_sin_global.empty() && arch_arena_[rank].cos_sin_global != nullptr) {
            ok &= (hipMemcpyAsync(arch_arena_[rank].cos_sin_global, h_cos_sin_global.data(),
                                  h_cos_sin_global.size() * sizeof(float),
                                  hipMemcpyHostToDevice, s) == hipSuccess);
        }
        if (!h_cos_sin_local.empty() && arch_arena_[rank].cos_sin_local != nullptr) {
            ok &= (hipMemcpyAsync(arch_arena_[rank].cos_sin_local, h_cos_sin_local.data(),
                                  h_cos_sin_local.size() * sizeof(float),
                                  hipMemcpyHostToDevice, s) == hipSuccess);
        }

        const size_t kv_layer_b = static_cast<size_t>(max_blocks) * blk_b;
        for (int l = range.start; l < range.end && ok; ++l) {
            st.k_cache[static_cast<size_t>(l)] = gpu_alloc(kv_layer_b, true, rank, "k_cache");
            st.v_cache[static_cast<size_t>(l)] = gpu_alloc(kv_layer_b, true, rank, "v_cache");
            ok = (st.k_cache[static_cast<size_t>(l)] != nullptr &&
                  st.v_cache[static_cast<size_t>(l)] != nullptr);
        }

        if (ok) {
            st.block_table    = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(max_reqs) * max_blocks_per_req * sizeof(int32_t), true, rank, "bt"));
            st.committed_slot = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(max_reqs) * sizeof(int32_t), true, rank, "cslot"));
            st.req_seq_lens   = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(max_reqs) * sizeof(int32_t), true, rank, "rsl"));
            ok = (st.block_table != nullptr && st.committed_slot != nullptr && st.req_seq_lens != nullptr);
        }

        if (ok && hipStreamSynchronize(s) != hipSuccess) ok = false;
        if (!ok) ok_all.store(false, std::memory_order_release);
    });

    if (!ok_all.load()) {
        free_state_pools(ctx);
        return false;
    }
    return true;
}

void GenericTransformerArch::free_state_pools(GpuContext& ctx) {
    if (total_ranks_ <= 0 && tp_size_ <= 0) return;
    ctx.parallel_for_ranks([&](int rank) {
        (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
        auto& st = states_[rank];
        for (void*& p : st.k_cache) hip_free_ptr(p);
        for (void*& p : st.v_cache) hip_free_ptr(p);
        hip_free_ptr(st.block_table);
        hip_free_ptr(st.committed_slot);
        hip_free_ptr(st.req_seq_lens);
        st = RankStatePools{};
        arch_arena_[rank]  = ArchScratch{};
        final_h_ptr_[rank] = nullptr;
    });
}

void GenericTransformerArch::free_weights(GpuContext& ctx) {
    if (total_ranks_ <= 0 && tp_size_ <= 0) return;
    auto free_lin = [](LinearWeight& lw) {
        hip_free_ptr(lw.bf16);
        hip_free_ptr(lw.mxfp8_w);
        hip_free_ptr(lw.mxfp8_s);
    };

    ctx.parallel_for_ranks([&](int rank) {
        (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
        auto& rw = weights_[rank];
        if (rw.lm_head_tied_alias) {
            rw.lm_head = nullptr;
            rw.lm_head_tied_alias = false;
        }
        hip_free_ptr(rw.embed_tokens);
        hip_free_ptr(rw.lm_head);
        hip_free_ptr(rw.lm_head_fp8);
        hip_free_ptr(rw.lm_head_scale);
        hip_free_ptr(rw.final_norm);

        for (auto& l : rw.layers) {
            hip_free_ptr(l.input_layernorm);
            hip_free_ptr(l.post_attention_layernorm);
            hip_free_ptr(l.pre_feedforward_layernorm);
            hip_free_ptr(l.post_feedforward_layernorm);
            free_lin(l.attn.qkv_proj);
            hip_free_ptr(l.attn.qkv_bias);
            hip_free_ptr(l.attn.q_norm);
            hip_free_ptr(l.attn.k_norm);
            free_lin(l.attn.o_proj);
            hip_free_ptr(l.attn.o_bias);
            free_lin(l.dense.gate_up_proj);
            free_lin(l.dense.down_proj);
            hip_free_ptr(l.moe.gate_w);
            hip_free_ptr(l.moe.router_bias);
            hip_free_ptr(l.moe.w13_bf16);
            hip_free_ptr(l.moe.w2_bf16);
            hip_free_ptr(l.moe.w13_fp8);
            hip_free_ptr(l.moe.s13_f32);
            hip_free_ptr(l.moe.w2_fp8);
            hip_free_ptr(l.moe.s2_f32);
            hip_free_ptr(l.moe.w13_mxfp4);
            hip_free_ptr(l.moe.s13_mxfp4);
            hip_free_ptr(l.moe.w2_mxfp4);
            hip_free_ptr(l.moe.s2_mxfp4);
            free_lin(l.moe.shared_gu);
            free_lin(l.moe.shared_dn);
            hip_free_ptr(l.moe.shared_gate);
        }
        rw = RankWeights{};
        sleep_mgr_.clear_rank(rank);
    });
    weights_loaded_        = false;
    sleep_mgr_.sleep_level = 0;
}

void GenericTransformerArch::free_resources(GpuContext& ctx) {
    if (total_ranks_ <= 0 && tp_size_ <= 0) return;
    free_state_pools(ctx);
    free_weights(ctx);
    tp_size_     = 0;
    pp_size_     = 1;
    ep_size_     = 1;
    total_ranks_ = 0;
}

// ============================================================================
// Sleep / Wake L1 (Host RAM Slab) & L2 (Full VRAM Free + Safetensors Reload)
// ============================================================================

bool GenericTransformerArch::sleep_weights(GpuContext& ctx, int level) {
    return sleep_mgr_.sleep(
        ctx, "generic", total_ranks_, tp_size_, weights_loaded_, level,
        [this](GpuContext& c) { free_weights(c); },
        [this](int rank) {
            if (weights_[rank].lm_head_tied_alias) weights_[rank].lm_head = nullptr;
        });
}

bool GenericTransformerArch::wake_weights(GpuContext& ctx, SafetensorsIndex* ckpt_for_l2) {
    return sleep_mgr_.wake(
        ctx, "generic", total_ranks_, ckpt_for_l2,
        [this](GpuContext& c, SafetensorsIndex& ckpt) { return load_weights(c, ckpt); },
        [this](int rank) {
            if (weights_[rank].lm_head_tied_alias) weights_[rank].lm_head = weights_[rank].embed_tokens;
        },
        models_common::NoopAllHook{},
        [this](int rank) {
            if (weights_[rank].lm_head_tied_alias) weights_[rank].lm_head = nullptr;
        });
}

int32_t* GenericTransformerArch::block_table_dev(int rank) const { return states_[rank].block_table; }
int32_t* GenericTransformerArch::committed_slot_dev(int rank) const { return states_[rank].committed_slot; }
int32_t* GenericTransformerArch::req_seq_lens_dev(int rank) const { return states_[rank].req_seq_lens; }
void*    GenericTransformerArch::final_hidden_for_spec_dev(int rank) const { return final_h_ptr_[rank]; }

// ============================================================================
// Linear & MoE Execution Helpers
// ============================================================================

void GenericTransformerArch::run_linear(
    GpuContext& ctx, int rank,
    const void* A_bf16, const LinearWeight& w, void* C_out,
    int M, int N, int K, bool out_is_f32, hipStream_t s) const
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (w.is_mxfp8()) {
        sybila_gemm_mxfp8_small_m(
            A_bf16, w.mxfp8_w, w.mxfp8_s, C_out,
            M, N, K, out_is_f32 ? 1 : 0, /*act_mode=*/0, 0.0f, /*nt_weights=*/1, s);
        return;
    }
    models_common::bf16_gemm<32>(ctx, rank, A_bf16, w.bf16, C_out, M, N, K, out_is_f32, /*nt_weights=*/true, s);
}

void GenericTransformerArch::run_moe_sublayer(
    GpuContext& ctx, int rank, int layer_idx,
    const MoeWeights& moe, int num_tokens,
    const LoraRuntimeView* lora, hipStream_t s)
{
    auto& ar = arch_arena_[rank];
    const int H          = hidden_size_;
    const int tp         = std::max(ctx.tp_size, 1);
    const bool ep_active = (ep_size_ > 1 && ep_size_ == tp);
    const int E          = params_.num_local_experts;
    const int topk       = params_.num_experts_per_tok;
    const int inter_l    = ep_active ? params_.moe_intermediate_size : (params_.moe_intermediate_size / tp);
    const int shared_il  = (params_.shared_expert_intermediate_size > 0)
                           ? (params_.shared_expert_intermediate_size / tp) : 0;

    // 1. Optional Shared Expert
    if (moe.has_shared && shared_il > 0 && ar.shared_out != nullptr) {
        const bool shared_has_lora = (lora != nullptr && lora->has_ffn_lora(layer_idx));

        if (!shared_has_lora && !moe.shared_gu.is_mxfp8() && !moe.shared_dn.is_mxfp8() &&
            moe.shared_gate != nullptr && params_.hidden_act == GenericActKind::kSwiGLU &&
            num_tokens <= 8)
        {
            sybila_shared_expert_fused_bf16(
                ar.h_norm, moe.shared_gu.bf16, moe.shared_dn.bf16, moe.shared_gate,
                ar.ffn_inter, ar.shared_out, num_tokens, H, shared_il, s);
        } else {
            run_linear(ctx, rank, ar.h_norm, moe.shared_gu, ar.ffn_gate_up,
                       num_tokens, 2 * shared_il, H, false, s);
            if (shared_has_lora) {
                lora->apply_packed_gate_up(layer_idx, ar.h_norm, ar.ffn_gate_up, num_tokens, H, shared_il, s);
            }
            if (params_.hidden_act == GenericActKind::kGeGLU) {
                sybila_std_geglu_bf16(ar.ffn_gate_up, ar.ffn_inter, num_tokens, shared_il,
                                      params_.geglu_approx_tanh ? 1 : 0, s);
            } else {
                sybila_swiglu_bf16(ar.ffn_gate_up, ar.ffn_inter, num_tokens, shared_il, 0.0f, s);
            }
            run_linear(ctx, rank, ar.ffn_inter, moe.shared_dn, ar.shared_out,
                       num_tokens, H, shared_il, false, s);
            if (shared_has_lora) {
                lora->apply(layer_idx, LoraTarget::kDownProj, ar.ffn_inter, shared_il, 0,
                            ar.shared_out, H, 0, num_tokens, shared_il, H, false, s);
            }
            if (moe.shared_gate != nullptr) {
                sybila_shared_expert_gate_mul(ar.h_norm, moe.shared_gate, ar.shared_out, num_tokens, H, s);
            }
        }
    }

    // 2. Router Top-K
    sybila_moe_router_topk(
        ar.h_norm, moe.gate_w, moe.router_bias,
        ar.topk_ids, ar.topk_weights,
        num_tokens, H, E, topk,
        SYBILA_ROUTER_SOFTMAX,
        params_.norm_topk_prob ? 1 : 0,
        params_.routed_scaling_factor, s);

    // 3. Routed Experts (BF16 / FP8 Block-128 / MXFP4; TP or EP)
    const int tp_rank = ctx.tp_rank_of(rank);
    if (moe.quant == GenericWeightQuantKind::kBF16) {
        const int32_t* active_topk_ids = ar.topk_ids;
        if (ep_active) {
            const ExpertRange er = ep_expert_range(E, ep_size_, tp_rank);
            sybila_moe_plan_groups_ep(
                ar.topk_ids, num_tokens, topk, er.start, er.count,
                ar.ep_local_topk_ids,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, s);
            active_topk_ids = ar.ep_local_topk_ids;
        }
        const int32_t act_kind = (params_.hidden_act == GenericActKind::kGeGLU)
            ? (params_.geglu_approx_tanh ? 1 : 2)
            : 0;
        sybila_std_moe_bf16_g1_act(
            ar.h_norm, moe.w13_bf16, active_topk_ids, ar.moe_inter,
            num_tokens, H, inter_l, topk, act_kind, s);
        sybila_std_moe_bf16_g2_reduce(
            ar.moe_inter, moe.w2_bf16, active_topk_ids, ar.topk_weights,
            ar.moe_out_f32, num_tokens, H, inter_l, topk, s);
        return;
    }

    const models_common::MoePlanBuffers plan{
        ar.topk_ids, ar.ep_local_topk_ids,
        ar.moe_exp_cnt, ar.moe_exp_off, ar.moe_sorted,
        ar.moe_tile_exp, ar.moe_tile_st, ar.moe_tile_cnt, ar.moe_num_tiles,
        ar.moe_out_f32
    };

    if (moe.quant == GenericWeightQuantKind::kFP8Block128) {
        const int n_sc_l = (inter_l + kFp8BlockSize - 1) / kFp8BlockSize;
        models_common::dispatch_moe_ep_or_tp<24>(
            plan, ep_active, num_tokens, H, E, ep_size_, tp_rank, topk, s,
            [&](const int32_t* active_ids) noexcept {
                sybila_moe_fp8_g1_swiglu(
                    ar.h_norm, moe.w13_fp8, moe.s13_f32, active_ids, ar.moe_inter,
                    num_tokens, H, inter_l, n_sc_l, topk, s);
                sybila_moe_fp8_g2_reduce(
                    ar.moe_inter, moe.w2_fp8, moe.s2_f32, active_ids, ar.topk_weights,
                    ar.moe_out_f32, num_tokens, H, inter_l, n_sc_l, topk, s);
            },
            [&](int max_tiles) noexcept {
                sybila_moe_fp8_grouped_g1_swiglu(
                    ar.h_norm, moe.w13_fp8, moe.s13_f32,
                    ar.moe_sorted, ar.moe_tile_exp, ar.moe_tile_st, ar.moe_tile_cnt,
                    ar.moe_num_tiles, max_tiles, ar.moe_inter,
                    H, inter_l, n_sc_l, topk, s);
                sybila_moe_fp8_grouped_g2_reduce(
                    ar.moe_inter, moe.w2_fp8, moe.s2_f32, ar.moe_sorted, ar.topk_weights,
                    ar.moe_tile_exp, ar.moe_tile_st, ar.moe_tile_cnt,
                    ar.moe_num_tiles, max_tiles, ar.moe_out_f32,
                    H, inter_l, n_sc_l, topk, s);
            });
        return;
    }

    // MXFP4 routed experts (SYBILA_MOE_ACT_SWIGLU)
    models_common::dispatch_moe_ep_or_tp<24>(
        plan, ep_active, num_tokens, H, E, ep_size_, tp_rank, topk, s,
        [&](const int32_t* active_ids) noexcept {
            sybila_moe_mxfp4_w1(
                ar.h_norm, moe.w13_mxfp4, moe.s13_mxfp4, active_ids, ar.moe_inter,
                num_tokens, H, inter_l, topk, SYBILA_MOE_ACT_SWIGLU, 0.0f, s);
            sybila_moe_mxfp4_w2_reduce(
                ar.moe_inter, moe.w2_mxfp4, moe.s2_mxfp4, active_ids, ar.topk_weights,
                ar.moe_out_f32, num_tokens, H, inter_l, topk, s);
        },
        [&](int max_tiles) noexcept {
            sybila_moe_mxfp4_grouped_w1(
                ar.h_norm, moe.w13_mxfp4, moe.s13_mxfp4,
                ar.moe_sorted, ar.moe_tile_exp, ar.moe_tile_st, ar.moe_tile_cnt,
                ar.moe_num_tiles, max_tiles, ar.moe_inter,
                H, inter_l, topk, SYBILA_MOE_ACT_SWIGLU, 0.0f, s);
            sybila_moe_mxfp4_grouped_w2_reduce(
                ar.moe_inter, moe.w2_mxfp4, moe.s2_mxfp4, ar.moe_sorted, ar.topk_weights,
                ar.moe_tile_exp, ar.moe_tile_st, ar.moe_tile_cnt,
                ar.moe_num_tiles, max_tiles, ar.moe_out_f32,
                H, inter_l, topk, s);
        });
}

// ============================================================================
// Target Forward Pass (Single Rank — Unified HIPGraph, PP x TP x EP, LoRA)
// ============================================================================

void GenericTransformerArch::forward_target_rank(
    GpuContext& ctx, int rank, const TargetForwardArgs& args)
{
    const int num_tokens = args.num_tokens;
    const int num_reqs   = args.num_reqs;
    if (num_tokens <= 0 || num_reqs <= 0) return;

    ensure_arch_scratch(ctx, rank);

    const bool is_prefill = (args.prefill_mode != 0);
    hipStream_t s         = ctx.decode_stream(rank, !is_prefill);
    const auto& w         = weights_[rank];
    auto&       ca        = ctx.arena[rank];
    auto&       ar        = arch_arena_[rank];
    auto&       st        = states_[rank];
    const auto& m         = ctx.manifest;

    const int  stage    = ctx.stage_of(rank);
    const int  tp_rank  = ctx.tp_rank_of(rank);
    const int  tp       = std::max(ctx.tp_size, 1);
    const bool is_first = ctx.is_first_stage(rank);
    const bool is_last  = ctx.is_last_stage(rank);
    const StageLayerRange range = layer_range_for_stage(num_layers_, std::max(ctx.pp_size, 1), stage);

    const int   H           = hidden_size_;
    const float eps         = (params_.rms_norm_eps > 0.0f) ? params_.rms_norm_eps : 1.0e-5f;
    const int   q_heads_l   = params_.local_q_heads(tp);
    const int   kv_heads_l  = params_.local_kv_heads(tp);
    const int   hd          = params_.head_dim;
    const int   q_dim_l     = q_heads_l * hd;
    const int   kv_dim_l    = kv_heads_l * hd;
    const int   qkv_rows    = q_dim_l + 2 * kv_dim_l;
    const int   dense_il    = (params_.intermediate_size > 0) ? (params_.intermediate_size / tp) : 0;
    const int   kv_fp8      = st.kv_fp8 ? 1 : 0;
    const float attn_scale  = params_.effective_attn_scale();
    const float attn_cap    = params_.attn_logit_softcapping;
    const int   gemma_norm  = params_.use_gemma_norm ? 1 : 0;
    const int   rope_interl = params_.rope_interleaved ? 1 : 0;
    const size_t split_slots = compute_split_slots(ca.max_toks, ca.max_dec_toks);
    const int    dev_id      = (rank >= 0 && static_cast<size_t>(rank) < ctx.cfg.device_ids.size())
        ? ctx.cfg.device_ids[static_cast<size_t>(rank)] : -1;
    const int    cu_count    = get_cached_cu_count(dev_id);
    const int    attn_splits = choose_decode_splits(
        args.max_ctx_len, num_tokens, q_heads_l, kv_heads_l, split_slots, cu_count, st.kv_fp8);

    const LoraRuntimeView* lora = (args.lora != nullptr) ? args.lora : lora_view_;
    const bool lora_active      = (lora != nullptr && lora->active);

    RankStageTimer timer(args.prof != nullptr && rank == ctx.last_stage_root() && !args.graph_capture_mode, s);

    auto apply_norm = [&](const void* src, const void* norm_w, void* dst) {
        if (params_.use_gemma_norm) {
            sybila_gemma_rmsnorm_bf16(src, norm_w, dst, num_tokens, H, H, eps, s);
        } else {
            sybila_rmsnorm_bf16(src, norm_w, dst, num_tokens, H, eps, s);
        }
    };

    // 0. Stage Entry
    void* pp_in  = (!is_first) ? ((args.pp_in_dev  != nullptr) ? args.pp_in_dev  : ca.pp_act_in)  : nullptr;
    void* pp_out = (!is_last)  ? ((args.pp_out_dev != nullptr) ? args.pp_out_dev : ca.pp_act_out) : nullptr;

    if (is_first) {
        sybila_vocab_parallel_embed_bf16(
            ca.step_input_ids, w.embed_tokens, ar.h_cur,
            num_tokens, H, 0, m.vocab_size, s);
        if (args.use_mm_embeds && ca.vis_embeds != nullptr && ca.vis_map != nullptr) {
            sybila_overlay_visual_embeds_bf16(ca.vis_embeds, ca.vis_map, ar.h_cur, num_tokens, H, s);
        }
        if (params_.scale_embeddings && params_.embed_scale != 1.0f) {
            sybila_std_scale_and_bias_bf16(ar.h_cur, nullptr, params_.embed_scale, num_tokens, H, s);
        }
    } else if (pp_in != nullptr) {
        (void)hipMemcpyAsync(ar.h_cur, pp_in,
                             static_cast<size_t>(num_tokens) * static_cast<size_t>(H) * sizeof(uint16_t),
                             hipMemcpyDeviceToDevice, s);
    }

    if (range.count() > 0) {
        apply_norm(ar.h_cur, w.layers[static_cast<size_t>(range.start)].input_layernorm, ar.h_norm);
    } else if (is_last && w.final_norm != nullptr) {
        apply_norm(ar.h_cur, w.final_norm, ar.h_norm);
    }
    timer.mark(StageTag::Embed);

    // 1. Decoder Layers
    for (int l = range.start; l < range.end; ++l) {
        const auto& lw = w.layers[static_cast<size_t>(l)];
        const bool is_stage_tail = (l + 1 == range.end);

        // --- Attention Sublayer ---
        run_linear(ctx, rank, ar.h_norm, lw.attn.qkv_proj, ar.attn_qkv,
                   num_tokens, qkv_rows, H, false, s);
        if (lora_active) {
            lora->apply_packed_qkv(l, ar.h_norm, ar.attn_qkv, num_tokens, H, q_dim_l, kv_dim_l, s);
        }

        const float* cos_sin = (params_.uses_local_rope(l) && ar.cos_sin_local != nullptr)
            ? ar.cos_sin_local
            : ar.cos_sin_global;

        sybila_std_qkv_norm_rope_kv_insert(
            ar.attn_qkv, qkv_rows, lw.attn.qkv_bias,
            lw.attn.q_norm, lw.attn.k_norm, cos_sin,
            ca.step_positions, ca.step_kv_slots,
            st.k_cache[static_cast<size_t>(l)], st.v_cache[static_cast<size_t>(l)],
            ar.attn_q, num_tokens, q_heads_l, kv_heads_l,
            hd, params_.rotary_dim, eps, gemma_norm, rope_interl, kv_fp8, s);

        const int win_size = params_.sliding_window_for_layer(l);
        if (is_prefill && num_tokens > 8) {
            sybila_std_paged_gqa_prefill(
                ar.attn_q,
                st.k_cache[static_cast<size_t>(l)], st.v_cache[static_cast<size_t>(l)],
                st.block_table, st.max_blocks_per_req,
                ca.step_tok_req_slot, ca.step_positions,
                ar.attn_out, num_tokens, q_heads_l, kv_heads_l,
                hd, attn_scale, attn_cap, win_size, kv_fp8, s);
        } else {
            sybila_std_paged_gqa_decode(
                ar.attn_q,
                st.k_cache[static_cast<size_t>(l)], st.v_cache[static_cast<size_t>(l)],
                st.block_table, st.max_blocks_per_req,
                ca.step_tok_req_slot, ca.step_positions,
                ar.attn_split_m, ar.attn_split_l, ar.attn_split_o, ar.attn_out,
                num_tokens, q_heads_l, kv_heads_l,
                hd, attn_splits, attn_scale, attn_cap, win_size, kv_fp8, s);
        }

        run_linear(ctx, rank, ar.attn_out, lw.attn.o_proj, ar.sublayer_out,
                   num_tokens, H, q_dim_l, false, s);
        if (lora_active) {
            lora->apply(l, LoraTarget::kOProj, ar.attn_out, q_dim_l, 0,
                        ar.sublayer_out, H, 0, num_tokens, q_dim_l, H, false, s);
        }
        timer.mark(StageTag::Attn);

        if (tp > 1 && lw.attn.o_bias == nullptr && !params_.use_gemma_norm && !params_.has_post_sublayer_norms) {
            sybila_xgmi_ar_residual_rmsnorm(
                &ctx.xgmi_peers[rank], ar.sublayer_out, 0, nullptr, 0,
                ar.h_cur, lw.post_attention_layernorm, ar.h_cur, ar.h_norm,
                num_tokens, H, eps, ctx.xgmi[rank].seq_cnt, s);
        } else {
            void* attn_red = ar.sublayer_out;
            if (tp > 1) {
                sybila_xgmi_allreduce(
                    &ctx.xgmi_peers[rank], ar.sublayer_out, 0, nullptr, 0,
                    ar.ar_out, num_tokens, H, ctx.xgmi[rank].seq_cnt, s);
                attn_red = ar.ar_out;
            }
            if (lw.attn.o_bias != nullptr) {
                sybila_std_scale_and_bias_bf16(attn_red, lw.attn.o_bias, 1.0f, num_tokens, H, s);
            }

            if (!params_.use_gemma_norm && !params_.has_post_sublayer_norms) {
                sybila_residual_add_rmsnorm_bf16(
                    attn_red, nullptr, ar.h_cur, lw.post_attention_layernorm,
                    ar.h_cur, ar.h_norm, num_tokens, H, eps, s);
            } else if (params_.has_post_sublayer_norms) {
                void* post_tmp = (attn_red == ar.sublayer_out) ? ar.ar_out : ar.sublayer_out;
                apply_norm(attn_red, lw.post_attention_layernorm, post_tmp);
                sybila_residual_add_rmsnorm_bf16(
                    post_tmp, nullptr, ar.h_cur, nullptr, ar.h_cur, nullptr, num_tokens, H, eps, s);
                apply_norm(ar.h_cur, lw.pre_feedforward_layernorm, ar.h_norm);
            } else {
                sybila_residual_add_rmsnorm_bf16(
                    attn_red, nullptr, ar.h_cur, nullptr, ar.h_cur, nullptr, num_tokens, H, eps, s);
                apply_norm(ar.h_cur, lw.post_attention_layernorm, ar.h_norm);
            }
        }
        timer.mark(StageTag::CommRes);

        // --- FFN / MoE Sublayer ---
        const void* next_norm_w = nullptr;
        if (!is_stage_tail) {
            next_norm_w = w.layers[static_cast<size_t>(l + 1)].input_layernorm;
        } else if (is_last) {
            next_norm_w = w.final_norm;
        }
        void* res_dst = (is_stage_tail && !is_last && pp_out != nullptr) ? pp_out : ar.h_cur;

        if (!lw.is_moe) {
            run_linear(ctx, rank, ar.h_norm, lw.dense.gate_up_proj, ar.ffn_gate_up,
                       num_tokens, 2 * dense_il, H, false, s);
            if (lora_active) {
                lora->apply_packed_gate_up(l, ar.h_norm, ar.ffn_gate_up, num_tokens, H, dense_il, s);
            }
            if (params_.hidden_act == GenericActKind::kGeGLU) {
                sybila_std_geglu_bf16(ar.ffn_gate_up, ar.ffn_inter, num_tokens, dense_il,
                                      params_.geglu_approx_tanh ? 1 : 0, s);
            } else {
                sybila_swiglu_bf16(ar.ffn_gate_up, ar.ffn_inter, num_tokens, dense_il, 0.0f, s);
            }
            run_linear(ctx, rank, ar.ffn_inter, lw.dense.down_proj, ar.sublayer_out,
                       num_tokens, H, dense_il, false, s);
            if (lora_active) {
                lora->apply(l, LoraTarget::kDownProj, ar.ffn_inter, dense_il, 0,
                            ar.sublayer_out, H, 0, num_tokens, dense_il, H, false, s);
            }
            timer.mark(StageTag::DenseFfn);

            if (tp > 1 && !params_.use_gemma_norm && !params_.has_post_sublayer_norms) {
                sybila_xgmi_ar_residual_rmsnorm(
                    &ctx.xgmi_peers[rank], ar.sublayer_out, 0, nullptr, 0,
                    ar.h_cur, next_norm_w, res_dst, next_norm_w ? ar.h_norm : nullptr,
                    num_tokens, H, eps, ctx.xgmi[rank].seq_cnt, s);
            } else {
                void* ffn_red = ar.sublayer_out;
                if (tp > 1) {
                    sybila_xgmi_allreduce(
                        &ctx.xgmi_peers[rank], ar.sublayer_out, 0, nullptr, 0,
                        ar.ar_out, num_tokens, H, ctx.xgmi[rank].seq_cnt, s);
                    ffn_red = ar.ar_out;
                }
                if (!params_.use_gemma_norm && !params_.has_post_sublayer_norms) {
                    sybila_residual_add_rmsnorm_bf16(
                        ffn_red, nullptr, ar.h_cur, next_norm_w,
                        res_dst, next_norm_w ? ar.h_norm : nullptr, num_tokens, H, eps, s);
                } else if (params_.has_post_sublayer_norms) {
                    void* post_tmp = (ffn_red == ar.sublayer_out) ? ar.ar_out : ar.sublayer_out;
                    apply_norm(ffn_red, lw.post_feedforward_layernorm, post_tmp);
                    sybila_residual_add_rmsnorm_bf16(
                        post_tmp, nullptr, ar.h_cur, nullptr, res_dst, nullptr, num_tokens, H, eps, s);
                    if (next_norm_w != nullptr) {
                        apply_norm(res_dst, next_norm_w, ar.h_norm);
                    }
                } else {
                    sybila_residual_add_rmsnorm_bf16(
                        ffn_red, nullptr, ar.h_cur, nullptr, res_dst, nullptr, num_tokens, H, eps, s);
                    if (next_norm_w != nullptr) {
                        apply_norm(res_dst, next_norm_w, ar.h_norm);
                    }
                }
            }
        } else {
            run_moe_sublayer(ctx, rank, l, lw.moe, num_tokens, lora, s);
            timer.mark(StageTag::Moe);

            if (!params_.use_gemma_norm && !params_.has_post_sublayer_norms) {
                sybila_xgmi_ar_residual_rmsnorm(
                    &ctx.xgmi_peers[rank], ar.moe_out_f32, 1,
                    lw.moe.has_shared ? ar.shared_out : nullptr, 1,
                    ar.h_cur, next_norm_w, res_dst, next_norm_w ? ar.h_norm : nullptr,
                    num_tokens, H, eps, ctx.xgmi[rank].seq_cnt, s);
            } else {
                sybila_xgmi_allreduce(
                    &ctx.xgmi_peers[rank], ar.moe_out_f32, 1,
                    lw.moe.has_shared ? ar.shared_out : nullptr, 1,
                    ar.ar_out, num_tokens, H, ctx.xgmi[rank].seq_cnt, s);
                void* ffn_red = ar.ar_out;
                if (params_.has_post_sublayer_norms) {
                    void* post_tmp = ar.sublayer_out;
                    apply_norm(ffn_red, lw.post_feedforward_layernorm, post_tmp);
                    sybila_residual_add_rmsnorm_bf16(
                        post_tmp, nullptr, ar.h_cur, nullptr, res_dst, nullptr, num_tokens, H, eps, s);
                    if (next_norm_w != nullptr) {
                        apply_norm(res_dst, next_norm_w, ar.h_norm);
                    }
                } else {
                    sybila_residual_add_rmsnorm_bf16(
                        ffn_red, nullptr, ar.h_cur, nullptr, res_dst, nullptr, num_tokens, H, eps, s);
                    if (next_norm_w != nullptr) {
                        apply_norm(res_dst, next_norm_w, ar.h_norm);
                    }
                }
            }
        }
        timer.mark(StageTag::CommRes);
    }

    // 2. Pipeline Handoff (Non-Final Stages)
    if (!is_last) {
        if (range.count() == 0 && pp_out != nullptr && pp_out != ar.h_cur) {
            (void)hipMemcpyAsync(pp_out, ar.h_cur,
                                 static_cast<size_t>(num_tokens) * static_cast<size_t>(H) * sizeof(uint16_t),
                                 hipMemcpyDeviceToDevice, s);
        }
        timer.finalize(args.prof);
        return;
    }

    // 3. Optional Spec Capture & LM-Head (Final Stage)
    if (args.capture_h_for_spec && ca.mtp_saved_target_h != nullptr) {
        (void)hipMemcpyAsync(
            ca.mtp_saved_target_h, ar.h_cur,
            static_cast<size_t>(num_tokens) * static_cast<size_t>(H) * sizeof(uint16_t),
            hipMemcpyDeviceToDevice, s);
    }

    const bool has_mxfp8_lm = (w.lm_head_fp8 != nullptr && w.lm_head_scale != nullptr);
    if (args.run_lm_head && args.lm_head_num_toks > 0 && (has_mxfp8_lm || w.lm_head != nullptr)) {
        const uint16_t* x_lm = static_cast<const uint16_t*>(ar.h_norm) +
                               static_cast<size_t>(args.lm_head_tok_offset) * static_cast<size_t>(H);
        const int vocab_local = ctx.cfg.vocab_local(m);
        // Note: c * tanh(x / c) is strictly monotonic, preserving exact greedy argmax!
        if (has_mxfp8_lm) {
            models_common::dispatch_lm_head_mxfp8(
                ctx, rank, x_lm, w.lm_head_fp8, w.lm_head_scale,
                args.lm_head_num_toks, H, vocab_local, tp_rank * vocab_local,
                args.output_full_logits, ca.pred_tokens, s, params_.final_logit_softcapping);
        } else {
            models_common::dispatch_lm_head_bf16(
                ctx, rank, x_lm, w.lm_head,
                args.lm_head_num_toks, H, vocab_local, tp_rank * vocab_local,
                args.output_full_logits, ca.pred_tokens, s, params_.final_logit_softcapping);
        }
        timer.mark(StageTag::LmHead);
    }

    timer.finalize(args.prof);
}

void GenericTransformerArch::forward_mtp_rank(
    GpuContext& /*ctx*/, int /*rank*/, const MtpForwardArgs& /*args*/)
{
    // Standard open-weight transformers have no built-in MTP head (use N-gram lookup spec if enabled).
}

// ============================================================================
// KV Block Copy, PrefixCache Boundary Snapshot/Restore & ARC Offload Slices
// ============================================================================

void GenericTransformerArch::reset_req_recurrent_state_rank(
    GpuContext& /*ctx*/, int rank, int req_slot, hipStream_t stream)
{
    auto& st = states_[rank];
    if (req_slot < 0 || req_slot >= st.max_reqs) return;
    if (st.committed_slot != nullptr) {
        (void)hipMemsetAsync(st.committed_slot + req_slot, 0, sizeof(int32_t), stream);
    }
    if (st.req_seq_lens != nullptr) {
        (void)hipMemsetAsync(st.req_seq_lens + req_slot, 0, sizeof(int32_t), stream);
    }
}

void GenericTransformerArch::copy_kv_block_rank(
    GpuContext& /*ctx*/, int rank,
    int32_t src_phys_block, int32_t dst_phys_block, hipStream_t stream)
{
    models_common::copy_kv_block_from_pools(
        states_[rank].max_blocks, src_phys_block, dst_phys_block, stream,
        [&](auto&& fn) { for_each_kv_pool(rank, fn); });
}

void GenericTransformerArch::snapshot_prefix_slot_rank(
    GpuContext& ctx, int rank,
    int /*req_slot*/, int /*pc_slot*/,
    int32_t boundary_src_block, int32_t boundary_dst_block,
    int /*boundary_pos*/, hipStream_t stream)
{
    if (boundary_src_block >= 0 && boundary_dst_block >= 0) {
        copy_kv_block_rank(ctx, rank, boundary_src_block, boundary_dst_block, stream);
    }
}

void GenericTransformerArch::restore_prefix_slot_rank(
    GpuContext& ctx, int rank,
    int /*pc_slot*/, int req_slot,
    int32_t boundary_src_block, int32_t boundary_dst_block,
    hipStream_t stream)
{
    auto& st = states_[rank];
    if (req_slot >= 0 && req_slot < st.max_reqs && st.committed_slot != nullptr) {
        (void)hipMemsetAsync(st.committed_slot + req_slot, 0, sizeof(int32_t), stream);
    }
    if (boundary_src_block >= 0 && boundary_dst_block >= 0) {
        copy_kv_block_rank(ctx, rank, boundary_src_block, boundary_dst_block, stream);
    }
}

void GenericTransformerArch::get_block_offload_slices(
    int rank, int32_t phys_block,
    std::vector<void*>& ptrs, std::vector<size_t>& sizes) const
{
    models_common::collect_kv_offload_slices(
        states_[rank].max_blocks, phys_block, ptrs, sizes,
        [&](auto&& fn) { for_each_kv_pool(rank, fn); });
}

} // namespace sybila
