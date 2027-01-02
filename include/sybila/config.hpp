#pragma once

#include "sybila/types.hpp"
#include "sybila/generic_transformer.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sybila {

// ============================================================================
// NemoChonk-Nano-95B Block Topology (40 Decoder Blocks across 72 Sublayers)
// ============================================================================

constexpr int kNemoChonkNumSublayers = 72;
constexpr int kNemoChonkNumBlocks    = 40;
constexpr int kNemoChonkNumGdpLayers = 32;
constexpr int kNemoChonkNumDsaLayers = 8;
constexpr int kNemoChonkNumDenseFfn  = 4;
constexpr int kNemoChonkNumMoeLayers = 28;

struct NemoChonkBlockSpec {
    int8_t block_idx;       // 0..39 sequential execution index
    int8_t attn_ckpt_layer; // Megatron `layers.{idx}.*` index for mixer (GDP or DSA)
    int8_t ffn_ckpt_layer;  // Megatron `layers.{idx}.*` index for FFN/MoE, or -1 if mixer-only
    bool   has_gdp;         // 32 blocks
    bool   has_dsa;         // 8 blocks
    bool   has_dense_ffn;   // 4 blocks (M-)
    bool   has_moe;         // 28 blocks (*E / ME)
    int8_t gdp_ordinal;     // 0..31 or -1
    int8_t dsa_ordinal;     // 0..7  or -1
    int8_t dense_ordinal;   // 0..3  or -1
    int8_t moe_ordinal;     // 0..27 or -1
};

constexpr NemoChonkBlockSpec kNemoChonkBlockSpecs[kNemoChonkNumBlocks] = {
    { 0,  0,  1, true,  false, true,  false,  0, -1,  0, -1},
    { 1,  2,  3, true,  false, true,  false,  1, -1,  1, -1},
    { 2,  4, -1, true,  false, false, false,  2, -1, -1, -1},
    { 3,  5,  5, false, true,  false, true,  -1,  0, -1,  0},
    { 4,  7,  7, true,  false, false, true,   3, -1, -1,  1},
    { 5,  9,  9, true,  false, false, true,   4, -1, -1,  2},
    { 6, 11, -1, true,  false, false, false,  5, -1, -1, -1},
    { 7, 12, 12, false, true,  false, true,  -1,  1, -1,  3},
    { 8, 14, 14, true,  false, false, true,   6, -1, -1,  4},
    { 9, 16, 16, true,  false, false, true,   7, -1, -1,  5},
    {10, 18, 18, true,  false, false, true,   8, -1, -1,  6},
    {11, 20, -1, true,  false, false, false,  9, -1, -1, -1},
    {12, 21, 21, false, true,  false, true,  -1,  2, -1,  7},
    {13, 23, 23, true,  false, false, true,  10, -1, -1,  8},
    {14, 25, 25, true,  false, false, true,  11, -1, -1,  9},
    {15, 27, 27, true,  false, false, true,  12, -1, -1, 10},
    {16, 29, -1, true,  false, false, false, 13, -1, -1, -1},
    {17, 30, 30, false, true,  false, true,  -1,  3, -1, 11},
    {18, 32, 32, true,  false, false, true,  14, -1, -1, 12},
    {19, 34, 34, true,  false, false, true,  15, -1, -1, 13},
    {20, 36, 36, true,  false, false, true,  16, -1, -1, 14},
    {21, 38, -1, true,  false, false, false, 17, -1, -1, -1},
    {22, 39, 39, false, true,  false, true,  -1,  4, -1, 15},
    {23, 41, 41, true,  false, false, true,  18, -1, -1, 16},
    {24, 43, 43, true,  false, false, true,  19, -1, -1, 17},
    {25, 45, 45, true,  false, false, true,  20, -1, -1, 18},
    {26, 47, -1, true,  false, false, false, 21, -1, -1, -1},
    {27, 48, 48, false, true,  false, true,  -1,  5, -1, 19},
    {28, 50, 50, true,  false, false, true,  22, -1, -1, 20},
    {29, 52, 52, true,  false, false, true,  23, -1, -1, 21},
    {30, 54, 54, true,  false, false, true,  24, -1, -1, 22},
    {31, 56, -1, true,  false, false, false, 25, -1, -1, -1},
    {32, 57, 57, false, true,  false, true,  -1,  6, -1, 23},
    {33, 59, 59, true,  false, false, true,  26, -1, -1, 24},
    {34, 61, 61, true,  false, false, true,  27, -1, -1, 25},
    {35, 63, -1, true,  false, false, false, 28, -1, -1, -1},
    {36, 64, 64, false, true,  false, true,  -1,  7, -1, 26},
    {37, 66, 66, true,  false, false, true,  29, -1, -1, 27},
    {38, 68, 69, true,  false, true,  false, 30, -1,  2, -1},
    {39, 70, 71, true,  false, true,  false, 31, -1,  3, -1},
};

// ============================================================================
// Family-Specific Manifest Parameter Blocks (parsed from params.json / config.json)
// ============================================================================

struct NemoChonkParams {
    // Wide Residual
    int   wide_num_residuals = 3;
    float wide_max_forget    = 0.1f;

    // 3-Householder GDP
    int   gdp_n_heads        = 24;
    int   gdp_qk_head_dim    = 128;
    int   gdp_v_head_dim     = 64;
    int   gdp_num_hh         = 3;
    int   gdp_conv_kernel    = 4;

    // DSA NoPE Sparse MQA + Lightning Indexer
    int   dsa_n_heads        = 16;
    int   dsa_n_kv_heads     = 1;
    int   dsa_head_dim       = 256;
    int   dsa_topk           = 2048;
    int   dsa_idx_n_heads    = 4;
    int   dsa_idx_head_dim   = 128;
    float dsa_idx_norm_eps   = 1.0e-6f;
    bool  dsa_fp8_indexer    = true;
    bool  dsa_fp8_kv_cache   = true;

    // Dense + Latent Shortcut MXFP4 MoE
    int   dense_inter_size   = 12288;
    int   num_experts        = 512;
    int   num_experts_per_tok = 10;
    int   moe_latent_dim     = 768;
    int   moe_inter_size     = 4096;
    int   shared_inter_size  = 4096;
    float routed_scale       = 3.16f;
    float clamp_relu2_scale  = 16.0f;
    bool  shortcut_moe_pos1  = true;

    // MTP-3
    int   mtp_n_layers       = 1;
    int   mtp_depth          = 3;
    bool  mtp_fp8_kv_cache   = false;
    bool  mtp_fp8_indexer    = true;

    // Pixtral Vision
    int   vision_depth       = 30;
    int   vision_hidden      = 2048;
    int   vision_heads       = 16;
    int   vision_inter       = 6144;
    int   vision_patch_size  = 14;
    int   vision_merge_size  = 2;
    int   vision_max_size    = 1540;
    int32_t image_break_id   = 12;
    int32_t image_end_id     = 13;

    std::string hybrid_layer_pattern =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
};

struct Qwen4Params {
    // HyperConnections
    int   hc_count           = 4;
    int   hc_lowrank         = 256;

    // GatedDeltaNet
    int   num_linear_layers  = 30;
    int   num_full_layers    = 10;
    int   full_attn_interval = 4;
    int   gdn_k_heads        = 16;
    int   gdn_v_heads        = 32;
    int   gdn_head_dim       = 128;
    int   gdn_conv_kernel    = 4;

    // Full Attention + QSA + 3D M-RoPE
    int   attn_q_heads       = 16;
    int   attn_kv_heads      = 2;
    int   attn_head_dim      = 256;
    int   attn_rotary_dim    = 64;
    float partial_rotary     = 0.25f;
    std::array<int, 3> mrope_section = {11, 11, 10};
    int   qsa_budget         = 2048;
    int   qsa_compress_ratio = 4;
    int   qsa_idx_q_heads    = 4;
    int   qsa_idx_kv_heads   = 1;
    int   qsa_idx_head_dim   = 128;

    // FP8 Block-128 MoE
    int   num_experts        = 256;
    int   num_experts_per_tok = 8;
    int   moe_inter_size     = 512;
    int   shared_inter_size  = 512;
    int   fp8_block_size     = 128;
    bool  norm_topk_prob     = true;

    // PLE 128-Shard FP8 N-gram
    int     ple_layer_idx    = 1; // 0-indexed (ple_layer_ids = [2])
    int     ple_ngram_size   = 3;
    int     ple_heads_per_ng = 8;
    int     ple_head_dim     = 128;
    int     ple_num_shards   = 128;
    int64_t ple_rows_per_sh  = 1250028;
    int     ple_conv_kernel  = 4;
    int     ple_conv_dil     = 3;

    // MTP
    int   mtp_num_layers     = 1;

    // Special token IDs
    int32_t im_start_id      = 248045;
    int32_t im_end_id        = 248046;
    int32_t vision_start_id  = 248053;
    int32_t vision_end_id    = 248054;

    // Qwen4 ViT
    int   vision_depth       = 27;
    int   vision_hidden      = 1152;
    int   vision_heads       = 16;
    int   vision_head_dim    = 72;
    int   vision_inter       = 4304;
    int   vision_patch_size  = 16;
    int   vision_merge_size  = 2;
};

struct Dsv41Params {
    // MLA + Sparse Attention
    int   num_target_layers  = 40;
    int   num_mtp_layers     = 3;
    int   num_heads          = 64;
    int   head_dim           = 512;
    int   nope_dim           = 448;
    int   rope_dim           = 64;
    int   q_lora_rank        = 1280;
    int   o_lora_rank        = 1024;
    int   o_groups           = 8;
    int   sliding_window     = 128;
    float compress_rope_theta = 160000.0f;
    float yarn_factor        = 16.0f;
    float yarn_beta_fast     = 32.0f;
    float yarn_beta_slow     = 1.0f;
    int   yarn_orig_max_pos  = 65536;

    std::array<int, 43> compress_ratios = {
        0, 0,
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        0, 0, 0
    };
    std::array<int, 4> kv_source_layer_ids    = {2, 8, 14, 20};
    std::array<int, 8> index_source_layer_ids = {2, 8, 14, 20, 24, 28, 32, 36};
    int   index_n_heads          = 32;
    int   index_head_dim         = 128;
    int   index_topk             = 512;
    int   candidate_source_layer = 20;
    int   candidate_topk_blocks  = 2048;
    int   candidate_block_size   = 8;

    // MoE + mHC
    int   n_routed_experts    = 384;
    int   n_shared_experts    = 1;
    int   num_experts_per_tok = 6;
    int   moe_inter_size      = 2304;
    float routed_scale        = 1.5f;
    float swiglu_limit        = 10.0f;
    int   hc_mult             = 4;
    int   hc_sinkhorn_iters   = 20;
    float hc_eps              = 1.0e-6f;
    float hc_post_mult        = 2.0f;

    // Engram
    std::array<int, 2>     engram_layer_ids      = {1, 14};
    std::array<int64_t, 2> engram_num_embeddings = {384006168LL, 384016682LL};
    int   engram_max_ngram        = 4;
    int   engram_n_heads          = 8;
    int   engram_head_dim         = 256;
    int   engram_pad_token_id     = 2;
    int   engram_compressed_vocab = 99092;

    // DSpark Speculator
    int     dspark_block_size         = 5;
    int32_t dspark_noise_token_id     = 128799;
    std::array<int, 3> dspark_target_layers = {37, 38, 39};
    int     dspark_markov_rank        = 256;
    int     dspark_n_routed_experts   = 128;
    int     dspark_num_experts_per_tok = 3;

    // Vision
    int   vision_depth       = 32;
    int   vision_hidden      = 1024;
    int   vision_heads       = 16;
    int   vision_inter       = 2816;
    int   vision_patch_size  = 14;
    int   vision_downsample  = 3;
    int   vision_max_tokens  = 1024;
    int   vision_min_pixels  = 295936;
};

// ============================================================================
// Auto-Detected Unified ModelManifest
// ============================================================================

struct ModelManifest {
    ModelFamily   family         = ModelFamily::kUnknown;
    TokenizerKind tokenizer_kind = TokenizerKind::kUnknown;
    ResidualKind  residual_kind  = ResidualKind::kStandard;
    SpecMode      spec_mode      = SpecMode::kNone;

    std::string model_dir;
    std::string arch_name;
    std::string model_type;

    int     vocab_size              = 0;
    int     hidden_size             = 0;
    int     num_layers              = 0;
    int     num_blocks              = 0;
    int     max_position_embeddings = 1048576;
    float   rms_norm_eps            = 1.0e-5f;
    float   rope_theta              = 10000.0f;
    bool    tied_embeddings         = false;
    bool    unemb_logits_in_fp32    = true;
    bool    has_vision              = false;

    int32_t bos_token_id   = -1;
    int32_t eos_token_id   = -1;
    std::vector<int32_t> eos_token_ids; // multi-EOS stop set (e.g. Qwen4: <|im_end|>=248046, <|endoftext|>=248044)
    int32_t pad_token_id   = -1;
    int32_t image_token_id = -1;
    int32_t think_start_id = -1;
    int32_t think_end_id   = -1;

    NemoChonkParams          nemochonk;
    Qwen4Params              qwen4;
    Dsv41Params              dsv41;
    GenericTransformerParams generic;

    bool is_eos_token(int32_t tok) const noexcept {
        if (tok < 0) return false;
        for (int32_t e : eos_token_ids) {
            if (e >= 0 && tok == e) return true;
        }
        return (eos_token_id >= 0 && tok == eos_token_id);
    }

    int prompt_seen_words() const noexcept {
        return (vocab_size + 31) / 32;
    }

    int xgmi_max_dim() const noexcept {
        switch (family) {
            case ModelFamily::kNemoChonk:
                return hidden_size + nemochonk.moe_latent_dim; // 3840 (piggyback AR!)
            case ModelFamily::kQwen4:
                return hidden_size;                            // 2048
            case ModelFamily::kDsv41:
                return hidden_size;                            // 5120
            default:
                return (hidden_size > 0) ? hidden_size : 4096;
        }
    }

    // BF16 activation width handed off across pipeline stages (PP > 1)
    int pp_activation_dim() const noexcept {
        switch (family) {
            case ModelFamily::kNemoChonk:
                return nemochonk.wide_num_residuals * hidden_size; // 3 * 3072 = 9216
            case ModelFamily::kQwen4:
                return qwen4.hc_count * hidden_size;               // 4 * 2048 = 8192
            case ModelFamily::kDsv41:
                return dsv41.hc_mult * hidden_size;                // 4 * 5120 = 20480
            default:
                return (hidden_size > 0) ? hidden_size : 4096;
        }
    }

    // Auto-detect model family & load all parameters from <model_dir>/params.json or config.json.
    // Pure CPU, 0 GPU dependency!
    static bool detect_and_load(const std::string& model_dir,
                                ModelManifest& out,
                                std::string* err = nullptr);
};

inline constexpr bool is_valid_parallel_degree(int v) noexcept {
    return v == 1 || v == 2 || v == 4 || v == 8;
}

inline bool validate_parallel_topology(int dp_size,
                                       int tp_size,
                                       int ep_size,
                                       int pp_size = 1,
                                       std::string* err = nullptr,
                                       bool cli_names = false) {
    if (!is_valid_parallel_degree(dp_size)) {
        if (err) *err = cli_names ? "--dp must be 1, 2, 4, or 8" : "dp_size must be 1, 2, 4, or 8";
        return false;
    }
    if (!is_valid_parallel_degree(tp_size)) {
        if (err) *err = cli_names ? "--tp must be 1, 2, 4, or 8" : "tp_size must be 1, 2, 4, or 8";
        return false;
    }
    if (!is_valid_parallel_degree(ep_size)) {
        if (err) *err = cli_names ? "--ep must be 1, 2, 4, or 8" : "ep_size must be 1, 2, 4, or 8";
        return false;
    }
    if (!is_valid_parallel_degree(pp_size)) {
        if (err) *err = cli_names ? "--pp must be 1, 2, 4, or 8" : "pp_size must be 1, 2, 4, or 8";
        return false;
    }
    if (dp_size > 1) {
        if (pp_size != 1) {
            if (err) {
                *err = cli_names
                    ? "--dp > 1 requires --pp 1 (Attn-DP + MoE-EP is incompatible with pipeline parallelism)"
                    : "Attn-DP + MoE-EP requires pp_size == 1 when dp_size > 1";
            }
            return false;
        }
        const int total = dp_size * tp_size;
        if (total <= 0 || total > kMaxTp) {
            if (err) {
                *err = cli_names
                    ? "--dp * --tp exceeds max supported ranks (8)"
                    : "dp_size * tp_size exceeds max supported ranks (8)";
            }
            return false;
        }
        if (ep_size != total && ep_size != dp_size) {
            if (err) {
                *err = cli_names
                    ? "When --dp > 1, --ep must equal --dp * --tp (e.g. DP=8+EP=8, DP=4xTP=2+EP=8) or --dp"
                    : "When dp_size > 1, ep_size must equal dp_size * tp_size or dp_size";
            }
            return false;
        }
        return true;
    }
    const int total = pp_size * tp_size;
    if (total <= 0 || total > kMaxTp) {
        if (err) {
            *err = cli_names
                ? "--pp * --tp exceeds max supported ranks (8)"
                : "pp_size * tp_size exceeds max supported ranks (8)";
        }
        return false;
    }
    if (ep_size > 1 && ep_size != tp_size) {
        if (err) {
            *err = cli_names
                ? "When --dp == 1 and --ep > 1, --ep must equal --tp"
                : "When dp_size == 1 and ep_size > 1, ep_size must equal tp_size";
        }
        return false;
    }
    return true;
}

// Worst-case step context length with 2*K sparse horizon (fixes Q9!)
inline constexpr int compute_max_step_ctx(int max_cur_seq_len, int spec_k) noexcept {
    const int k = (spec_k > 0) ? spec_k : 0;
    const int horizon = (k >= 2) ? (2 * k) : (k + 1);
    return max_cur_seq_len + horizon;
}

// ============================================================================
// Hybrid PP x TP Stage Partitioning Helpers (Pure CPU, 0 GPU dependency!)
// Layout: global_rank = stage * tp_size + tp_rank, total_ranks = pp_size * tp_size <= 8.
// Each stage forms an independent tp_size-wide UVA P2P xGMI group (e.g. PP=4 x TP=2 keeps
// every AllReduce strictly inside the 200 GB/s intra-card MI250 die-to-die link!).
// ============================================================================

struct StageLayerRange {
    int start = 0; // inclusive
    int end   = 0; // exclusive

    constexpr int  count() const noexcept { return (end > start) ? (end - start) : 0; }
    constexpr bool contains(int idx) const noexcept { return idx >= start && idx < end; }
};

inline constexpr int stage_of_rank(int global_rank, int tp_size) noexcept {
    return (tp_size > 0) ? (global_rank / tp_size) : 0;
}

inline constexpr int tp_rank_of(int global_rank, int tp_size) noexcept {
    return (tp_size > 0) ? (global_rank % tp_size) : global_rank;
}

inline constexpr int global_rank_of(int stage, int tp_rank, int tp_size) noexcept {
    return stage * ((tp_size > 0) ? tp_size : 1) + tp_rank;
}

inline constexpr StageLayerRange layer_range_for_stage(int num_layers, int pp_size, int stage) noexcept {
    if (num_layers <= 0) return {0, 0};
    const int pp = (pp_size > 0) ? pp_size : 1;
    if (stage < 0 || stage >= pp) return {num_layers, num_layers};
    const int base = num_layers / pp;
    const int rem  = num_layers % pp;
    const int s    = stage * base + ((stage < rem) ? stage : rem);
    const int cnt  = base + ((stage < rem) ? 1 : 0);
    return {s, s + cnt};
}

// ============================================================================
// Zero-All-to-All Expert Parallelism (TP+EP, DP=1) Partitioning Helpers
// When ep_size == tp_size (> 1), each rank owns a contiguous slice of
// [start, start + count) experts with FULL moe_inter_size (identical VRAM/GPU).
// ============================================================================

struct ExpertRange {
    int start = 0; // inclusive first global expert id owned by this rank
    int count = 0; // number of local experts owned by this rank

    constexpr int  end() const noexcept { return start + count; }
    constexpr bool contains(int eid) const noexcept { return eid >= start && eid < start + count; }
};

inline constexpr ExpertRange ep_expert_range(int num_experts, int ep_size, int tp_rank) noexcept {
    if (num_experts <= 0) return {0, 0};
    if (ep_size <= 1) return {0, num_experts};
    if (tp_rank < 0 || tp_rank >= ep_size) return {num_experts, 0};
    const int base  = num_experts / ep_size;
    const int rem   = num_experts % ep_size;
    const int start = tp_rank * base + ((tp_rank < rem) ? tp_rank : rem);
    const int count = base + ((tp_rank < rem) ? 1 : 0);
    return {start, count};
}

// ============================================================================
// Unified Runtime EngineConfig
// ============================================================================

struct EngineConfig {
    std::string model_dir;
    std::string opt_dir;                                // optional HSACO dir override (auto-discovered by default)
    std::string kernel_backend = "auto";                // auto | generic | gfx90a | gfx942 | gfx950 | rdna
    ModelFamily force_family = ModelFamily::kUnknown;   // auto-detect when kUnknown

    int tp_size = 2;                                    // intra-stage TP: 1, 2, 4, or 8
    int pp_size = 1;                                    // pipeline stages: 1, 2, 4, or 8 (pp*tp <= 8)
    int dp_size = 1;                                    // Attn-DP groups: 1, 2, 4, or 8 (dp*tp <= 8, pp==1 when dp>1)
    int ep_size = 1;                                    // MoE-EP: 1 (off), == tp_size (DP=1), or == dp_size*tp_size / dp_size (DP>1)
    // Default sequential device order (0..kMaxTp-1); overridden by --devices or profile JSON.
    std::array<int, kMaxTp> device_ids = {0, 1, 2, 3, 4, 5, 6, 7};

    int total_ranks() const noexcept {
        const int tp = (tp_size > 0) ? tp_size : 1;
        if (dp_size > 1) return dp_size * tp;
        return ((pp_size > 0) ? pp_size : 1) * tp;
    }

    bool is_dp_active() const noexcept {
        return dp_size > 1;
    }

    bool is_ep_active() const noexcept {
        if (ep_size <= 1) return false;
        if (dp_size > 1) return ep_size == dp_size * tp_size || ep_size == dp_size;
        return ep_size == tp_size;
    }

    int      max_batch_size     = 16;
    int      max_seq_len        = 8192;                 // up to 1,048,576
    int      max_batched_tokens = 4096;
    int      prefill_chunk_size = 4096;
    int      prefix_cache_slots = 64;                   // 0 to disable; auto-capped on tight VRAM
    int      kv_pool_tokens     = 0;                    // 0 = auto-size paged KV pool from VRAM
    uint64_t cpu_offload_bytes  = 0;                    // optional /dev/shm ARC offload (0 = disabled)

    int  spec_k                 = -1;                   // -1 = model default, 0 = disabled, 1..kMaxSpecK
    bool load_spec              = true;                 // load MTP / DSpark weights
    bool load_ple               = true;                 // Qwen4 PLE table
    bool ple_on_host            = true;                 // Qwen4 NUMA-pinned host-mapped PLE
    bool load_engram            = true;                 // DSV4.1 Engram
    bool load_vision            = false;                // load vision tower (or external VisionFrontend)

    bool kv_quant               = true;                 // FP8 (NemoChonk/DSV4.1) / NVFP4 (Qwen4) KV
    bool idx_fp8                = true;                 // FP8 indexer K cache
    bool use_mxfp8_decode       = true;                 // MXFP8 decode GEMM + lossless draft-only lm_head
    bool quant_lm_head_mxfp8    = false;                // opt-in online BF16->MXFP8 lm_head quantization (50% VRAM & ~2x speed; false = 100% BF16 default)
    bool enable_short_bypass    = true;                 // exact dense causal bypass <= sparse budget
    bool enable_hipgraph        = true;                 // Unified Single-HIPGraph decode/verify
    bool enable_dual_stream     = false;                // opt-in aux stream overlap (false = zero-jitter MI250 HIPGraph default per #156!)
    bool enable_track_a_cumask  = false;                // optional Track-A-v2 CU-masked decode streams
    int  track_a_main_cus       = 96;                   // 96, 88, or 80 when Track-A-v2 is active
    bool enable_hsaco           = true;                 // DSV4.1 optional Level-3 HSACO fast path
    bool enable_sliding_k       = false;                // Adaptive Wave 21 Sliding-K speculative depth
    bool enable_ngram_spec      = true;                 // Zero-weight Prompt Lookup N-gram drafter (when spec_k==0)
    int  ngram_spec_k           = 5;                    // Max N-gram draft lookahead (0..kMaxSpecK)
    bool adaptive_prefill_chunk = true;                 // Tighten prefill chunk size under active decode for smooth TBT
    bool profile_stages         = false;
    int  burst_steps            = 1;                    // multi-step GPU burst (1..kRingDepth)

    // Dynamic Multi-LoRA & optional zero-overhead startup merge
    int  max_loras              = 8;                    // max concurrent hot-loaded LoRA adapters (0 = disable pool)
    int  max_lora_rank          = 64;                   // max LoRA rank r supported by GPU pool
    std::vector<std::pair<std::string, std::string>> initial_loras; // (name, adapter_dir)
    std::string lora_dir;                               // optional directory auto-scanned for PEFT subdirs
    std::string lora_merge_path;                        // optional single PEFT adapter merged into BF16 base weights at load

    int vocab_local(const ModelManifest& m) const noexcept {
        return (tp_size > 0) ? (m.vocab_size / tp_size) : m.vocab_size;
    }
};

// Compute unified paged KV pool block count from model-reported bytes_per_block & non_kv_vram_bytes.
inline int compute_unified_kv_pool_blocks(
    const EngineConfig& cfg,
    size_t gpu_total_bytes,
    size_t bytes_per_block,
    size_t non_kv_vram_bytes,
    int    kv_block_size = kKvBlockSize) noexcept
{
    const int max_reqs = (cfg.max_batch_size > 0) ? cfg.max_batch_size : 1;
    const int max_seq_len = (cfg.max_seq_len >= kv_block_size) ? cfg.max_seq_len : kv_block_size;
    const int max_blocks_per_req = (max_seq_len + kv_block_size - 1) / kv_block_size + 2;

    if (cfg.kv_pool_tokens > 0) {
        const int64_t req_blks =
            (static_cast<int64_t>(cfg.kv_pool_tokens) + kv_block_size - 1) / kv_block_size;
        return static_cast<int>(std::max<int64_t>(req_blks, max_blocks_per_req));
    }
    if (bytes_per_block == 0) return max_blocks_per_req;

    const size_t avail_bytes =
        (gpu_total_bytes > non_kv_vram_bytes) ? (gpu_total_bytes - non_kv_vram_bytes) : 0ULL;
    const int64_t budget_blocks = static_cast<int64_t>(avail_bytes / bytes_per_block);

    int eff_pc_slots = (cfg.prefix_cache_slots > 0) ? cfg.prefix_cache_slots : 0;
    if (cfg.total_ranks() <= 1 && eff_pc_slots > 4) eff_pc_slots = 4;

    const int extra_blocks = (eff_pc_slots > 0) ? (65536 / kv_block_size) : (8192 / kv_block_size);
    const int64_t min_blocks = static_cast<int64_t>(max_blocks_per_req) + extra_blocks;
    const int64_t demand_blocks = std::max<int64_t>(
        static_cast<int64_t>(max_reqs + eff_pc_slots) * max_blocks_per_req,
        min_blocks);

    if (budget_blocks >= demand_blocks) return static_cast<int>(demand_blocks);
    if (budget_blocks > 0) return static_cast<int>(budget_blocks);
    return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(max_blocks_per_req, 128)));
}

} // namespace sybila
