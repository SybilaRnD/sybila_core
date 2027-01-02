#pragma once

#include "sybila/detail/dtype_conv.hpp"
#include "sybila/types.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#if __has_include("runtime/mini_json.hpp")
#include "runtime/mini_json.hpp"
#endif

namespace sybila {

struct ModelManifest;
struct EngineConfig;

namespace json {
struct JsonValue;
} // namespace json

// ============================================================================
// Universal Parametric Open-Weight Dense & MoE Transformer Specification
//
// Covers:
//   - Llama 2 / 3 / 3.1 / 3.2 / 3.3 / 4 (Dense & MoE, Llama3 RoPE, QK-norm)
//   - Qwen2 / Qwen2.5 (Dense & MoE, QKV bias, YaRN, optional SWA)
//   - Qwen3 (Dense & MoE, standard QK-norm, sparse step, explicit head_dim)
//   - Mistral / Mixtral (SWA, block_sparse_moe w1/w2/w3)
//   - Gemma 2 / Gemma 3 (Gemma 1+w norm, 4 norms/layer, embed sqrt(H) scale,
//                        GeGLU, query_pre_attn_scalar, attn & final logit
//                        softcap, alternating / 5:1 SWA, dual RoPE theta,
//                        Gemma3 QK-norm, VLM text_config unwrapping)
//
// Pure C++20, ZERO GPU / HIP dependency! Safe to include before or after
// `sybila/config.hpp`.
// ============================================================================

enum class GenericSubFamily : uint8_t {
    kUnknown      = 0,
    kLlama        = 1,
    kLlama4       = 2,
    kQwen2        = 3,
    kQwen2Moe     = 4,
    kQwen3        = 5,
    kQwen3Moe     = 6,
    kMistral      = 7,
    kMixtral      = 8,
    kGemma2       = 9,
    kGemma3       = 10,
    kGenericDense = 11,
    kGenericMoe   = 12,
};

inline const char* generic_subfamily_name(GenericSubFamily sf) noexcept {
    switch (sf) {
        case GenericSubFamily::kLlama:        return "llama";
        case GenericSubFamily::kLlama4:       return "llama4";
        case GenericSubFamily::kQwen2:        return "qwen2";
        case GenericSubFamily::kQwen2Moe:     return "qwen2_moe";
        case GenericSubFamily::kQwen3:        return "qwen3";
        case GenericSubFamily::kQwen3Moe:     return "qwen3_moe";
        case GenericSubFamily::kMistral:      return "mistral";
        case GenericSubFamily::kMixtral:      return "mixtral";
        case GenericSubFamily::kGemma2:       return "gemma2";
        case GenericSubFamily::kGemma3:       return "gemma3";
        case GenericSubFamily::kGenericDense: return "generic_dense";
        case GenericSubFamily::kGenericMoe:   return "generic_moe";
        default:                              return "unknown";
    }
}

enum class GenericActKind : uint8_t {
    kSwiGLU = 0, // silu(gate) * up
    kGeGLU  = 1, // gelu_tanh(gate) * up (or exact erf when geglu_approx_tanh == false)
};

enum class GenericRopeScalingKind : uint8_t {
    kNone       = 0,
    kLinear     = 1,
    kDynamicNtk = 2,
    kLlama3     = 3,
    kYarn       = 4,
};

enum class GenericWeightQuantKind : uint8_t {
    kBF16        = 0, // BF16 / FP16 / FP32 promoted to BF16
    kFP8Block128 = 1, // FP8 E4M3FN with 128x128 block weight_scale_inv
    kMXFP4       = 2, // OCP MXFP4 E2M1 + block-32 UE8M0 weight_scale
};

enum class GenericMoeNamingKind : uint8_t {
    kAuto           = 0,
    kMlpExperts     = 1, // mlp.experts.{e}.{gate,up,down}_proj
    kBlockSparseMoe = 2, // block_sparse_moe.experts.{e}.{w1,w3,w2}
};

// Standard GQA Paged KV Cache per-(phys_blk, kv_head, tok_in_blk) row stride in bytes:
//   - BF16: head_dim * 2 bytes
//   - FP8 E4M3FN: head_dim FP8 bytes (rounded up to 4B) + 4B FP32 per-head-token scale
inline constexpr int32_t std_kv_bf16_row_bytes(int32_t head_dim) noexcept {
    return (head_dim > 0) ? (head_dim * 2) : 0;
}

inline constexpr int32_t std_kv_fp8_scale_offset(int32_t head_dim) noexcept {
    return (head_dim > 0) ? ((head_dim + 3) & ~3) : 0;
}

inline constexpr int32_t std_kv_fp8_row_bytes(int32_t head_dim) noexcept {
    return (head_dim > 0) ? (std_kv_fp8_scale_offset(head_dim) + 4) : 0;
}

inline constexpr int32_t std_kv_row_bytes(int32_t head_dim, bool kv_fp8) noexcept {
    return kv_fp8 ? std_kv_fp8_row_bytes(head_dim) : std_kv_bf16_row_bytes(head_dim);
}

// Forward-compatible resolution of ModelFamily::kGeneric (works before and after
// coordinator adds `kGeneric = 4` to enum class ModelFamily in types.hpp).
template <typename FamilyEnum = ModelFamily>
inline constexpr FamilyEnum generic_model_family_enum() noexcept {
    if constexpr (requires { FamilyEnum::kGeneric; }) {
        return FamilyEnum::kGeneric;
    } else {
        return static_cast<FamilyEnum>(4);
    }
}

namespace detail {

inline std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv.size(), '\0');
    for (size_t i = 0; i < sv.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(sv[i])));
    }
    return out;
}

inline constexpr int generic_stage_layer_count(int num_layers, int pp_size, int stage) noexcept {
    if (num_layers <= 0) return 0;
    const int pp = (pp_size > 0) ? pp_size : 1;
    if (stage < 0 || stage >= pp) return 0;
    const int base = num_layers / pp;
    const int rem  = num_layers % pp;
    return base + ((stage < rem) ? 1 : 0);
}

inline constexpr int generic_stage_layer_start(int num_layers, int pp_size, int stage) noexcept {
    if (num_layers <= 0) return 0;
    const int pp = (pp_size > 0) ? pp_size : 1;
    if (stage <= 0) return 0;
    if (stage >= pp) return num_layers;
    const int base = num_layers / pp;
    const int rem  = num_layers % pp;
    return stage * base + ((stage < rem) ? stage : rem);
}

inline constexpr int generic_ep_local_count(int num_experts, int ep_size, int tp_rank) noexcept {
    if (num_experts <= 0) return 0;
    if (ep_size <= 1) return num_experts;
    if (tp_rank < 0 || tp_rank >= ep_size) return 0;
    const int base = num_experts / ep_size;
    const int rem  = num_experts % ep_size;
    return base + ((tp_rank < rem) ? 1 : 0);
}

inline constexpr size_t generic_align_up(size_t n, size_t a) noexcept {
    return ::sybila::align_up(n, a);
}

} // namespace detail

// ============================================================================
// GenericTransformerParams — Complete Parametric Architecture Descriptor
// ============================================================================

struct GenericTransformerParams {
    GenericSubFamily subfamily = GenericSubFamily::kUnknown;

    // Attention geometry & options
    int   num_attention_heads     = 32;
    int   num_key_value_heads     = 8;
    int   head_dim                = 128;
    float query_pre_attn_scalar   = 0.0f;  // 0 => head_dim; Gemma2-27B=144, Gemma2-9B/3=256
    float attn_scale              = 0.0f;  // 0 => 1 / sqrt(query_pre_attn_scalar or head_dim)
    bool  use_qk_norm             = false; // Qwen3, Gemma3, Llama4
    bool  qkv_bias                = false; // Qwen2 / Qwen2.5
    bool  o_proj_bias             = false;
    float attn_logit_softcapping  = 0.0f;  // Gemma2 = 50.0f; 0 = disabled
    float final_logit_softcapping = 0.0f;  // Gemma2 = 30.0f; 0 = disabled

    // Sliding Window Attention (SWA)
    bool             use_sliding_window     = false;
    int              sliding_window         = 0; // 0 = global causal
    int              sliding_window_pattern = 0; // 0 = uniform, 2 = Gemma2 (even=SWA), 6 = Gemma3 (5:1)
    int              max_window_layers      = 0; // Qwen2: layers >= max_window_layers use SWA
    std::vector<int> layer_sliding_window;       // [num_layers]: 0 = global, >0 = window_size

    // Norms, residual & embeddings
    float rms_norm_eps            = 1.0e-5f;
    bool  use_gemma_norm          = false; // (1.0 + w) RMSNorm (Gemma 2 / 3)
    bool  has_post_sublayer_norms = false; // Gemma 2 / 3: 4 norms per layer
    bool  tie_word_embeddings     = false;
    bool  scale_embeddings        = false; // Gemma 2 / 3: embed * sqrt(hidden_size)
    float embed_scale             = 1.0f;

    // Rotary Positional Embedding (RoPE)
    double                 rope_theta            = 10000.0;
    double                 rope_local_theta      = 0.0;   // Gemma 3 local SWA RoPE theta (10000.0)
    float                  partial_rotary_factor = 1.0f;
    int                    rotary_dim            = 128;   // even, in [0 .. head_dim]
    bool                   rope_interleaved      = false; // false = NeoX rotate-half
    GenericRopeScalingKind rope_scaling_kind     = GenericRopeScalingKind::kNone;
    double                 rope_scaling_factor   = 1.0;
    double                 rope_low_freq_factor  = 1.0;   // Llama 3
    double                 rope_high_freq_factor = 4.0;   // Llama 3
    int                    rope_orig_max_pos     = 8192;  // Llama 3 / YaRN / Dynamic NTK
    double                 yarn_beta_fast        = 32.0;
    double                 yarn_beta_slow        = 1.0;
    double                 yarn_mscale           = 1.0;
    double                 yarn_mscale_all_dim   = 0.0;
    double                 yarn_attn_factor      = 1.0;

    // FFN / MoE
    GenericActKind       hidden_act                      = GenericActKind::kSwiGLU;
    bool                 geglu_approx_tanh               = true;
    int                  intermediate_size               = 0;
    bool                 is_moe                          = false;
    int                  num_local_experts               = 0;
    int                  num_experts_per_tok             = 0;
    int                  moe_intermediate_size           = 0;
    int                  shared_expert_intermediate_size = 0;
    bool                 has_shared_expert_gate          = false;
    bool                 norm_topk_prob                  = true;
    float                routed_scaling_factor           = 1.0f;
    int                  decoder_sparse_step             = 1;
    std::vector<int>     mlp_only_layers;
    GenericMoeNamingKind moe_naming                      = GenericMoeNamingKind::kAuto;

    // Quantization & Checkpoint Layout
    GenericWeightQuantKind weight_quant     = GenericWeightQuantKind::kBF16;
    GenericWeightQuantKind moe_weight_quant = GenericWeightQuantKind::kBF16;
    int                    fp8_block_size   = 128;
    std::string            quant_method;
    bool                   is_vl_wrapped    = false;

    // ------------------------------------------------------------------------
    // Derived Geometry & Partitioning Helpers (0% GPU)
    // ------------------------------------------------------------------------

    int gqa_ratio() const noexcept {
        return (num_key_value_heads > 0) ? (num_attention_heads / num_key_value_heads) : 1;
    }

    int local_q_heads(int tp_size) const noexcept {
        const int tp = (tp_size > 0) ? tp_size : 1;
        return (num_attention_heads >= tp) ? (num_attention_heads / tp) : 1;
    }

    // Handles BOTH num_kv_heads >= tp_size (sharded) AND num_kv_heads < tp_size (replicated 1 KV head/rank)
    int local_kv_heads(int tp_size) const noexcept {
        const int tp = (tp_size > 0) ? tp_size : 1;
        return (num_key_value_heads >= tp) ? (num_key_value_heads / tp) : 1;
    }

    int local_kv_head_start(int tp_rank, int tp_size) const noexcept {
        const int tp = (tp_size > 0) ? tp_size : 1;
        if (num_key_value_heads >= tp) {
            return tp_rank * (num_key_value_heads / tp);
        }
        return (tp_rank * num_key_value_heads) / tp;
    }

    int local_qkv_rows(int tp_size) const noexcept {
        return (local_q_heads(tp_size) + 2 * local_kv_heads(tp_size)) * head_dim;
    }

    float effective_attn_scale() const noexcept {
        if (attn_scale > 0.0f) return attn_scale;
        const float denom = (query_pre_attn_scalar > 0.0f)
            ? query_pre_attn_scalar
            : static_cast<float>((head_dim > 0) ? head_dim : 128);
        return 1.0f / std::sqrt(denom);
    }

    bool is_moe_layer(int layer_idx) const noexcept {
        if (!is_moe || num_local_experts <= 0 || num_experts_per_tok <= 0) return false;
        for (int ml : mlp_only_layers) {
            if (ml == layer_idx) return false;
        }
        if (decoder_sparse_step > 1) {
            return ((layer_idx + 1) % decoder_sparse_step) == 0;
        }
        return true;
    }

    int sliding_window_for_layer(int layer_idx) const noexcept {
        if (layer_idx >= 0 && static_cast<size_t>(layer_idx) < layer_sliding_window.size()) {
            return layer_sliding_window[static_cast<size_t>(layer_idx)];
        }
        if (!use_sliding_window || sliding_window <= 0) return 0;
        if (sliding_window_pattern == 2) {
            // Gemma 2: even layers use SWA, odd layers use global attention
            return ((layer_idx & 1) == 0) ? sliding_window : 0;
        }
        if (sliding_window_pattern > 2) {
            // Gemma 3: every Nth layer ((l+1)%N == 0) is global, others are SWA
            return (((layer_idx + 1) % sliding_window_pattern) == 0) ? 0 : sliding_window;
        }
        if (max_window_layers > 0) {
            // Qwen2: bottom max_window_layers are global, upper layers use SWA
            return (layer_idx >= max_window_layers) ? sliding_window : 0;
        }
        return sliding_window;
    }

    bool uses_local_rope(int layer_idx) const noexcept {
        return (rope_local_theta > 0.0 && rope_local_theta != rope_theta) &&
               (sliding_window_for_layer(layer_idx) > 0);
    }

    bool has_dual_rope_tables() const noexcept {
        return rope_local_theta > 0.0 && std::fabs(rope_local_theta - rope_theta) > 1.0e-6;
    }

    // ------------------------------------------------------------------------
    // Pure-CPU RoPE Cos/Sin Table Builder (FP64 precision -> FP32 table)
    // Layout: out_cos_sin[pos * rotary_dim + i]        = cos(pos * inv_freq[i]) * attn_factor
    //         out_cos_sin[pos * rotary_dim + half + i] = sin(pos * inv_freq[i]) * attn_factor
    // ------------------------------------------------------------------------
    void build_rope_cos_sin_table(int max_pos, bool local_rope, std::vector<float>& out_cos_sin) const {
        if (max_pos <= 0 || rotary_dim <= 0) {
            out_cos_sin.clear();
            return;
        }
        constexpr double kPi = 3.1415926535897932384626433832795;
        const int half = rotary_dim / 2;
        const double base_theta = (local_rope && rope_local_theta > 0.0)
            ? rope_local_theta
            : ((rope_theta > 0.0) ? rope_theta : 10000.0);

        std::vector<double> inv_freq(static_cast<size_t>(half), 0.0);
        double attn_factor = 1.0;

        // Local SWA layers (Gemma 3) always use unscaled local theta
        const GenericRopeScalingKind eff_kind = local_rope ? GenericRopeScalingKind::kNone : rope_scaling_kind;
        const double factor = (rope_scaling_factor > 0.0) ? rope_scaling_factor : 1.0;

        if (eff_kind == GenericRopeScalingKind::kDynamicNtk && factor > 1.0 && rotary_dim > 2) {
            const double orig = (rope_orig_max_pos > 0) ? static_cast<double>(rope_orig_max_pos) : 8192.0;
            const double seq_ratio = std::max(static_cast<double>(max_pos) / orig, 1.0);
            const double scale_arg = (factor * seq_ratio) - (factor - 1.0);
            const double eff_base = base_theta * std::pow(std::max(scale_arg, 1.0),
                                                          static_cast<double>(rotary_dim) / static_cast<double>(rotary_dim - 2));
            for (int i = 0; i < half; ++i) {
                inv_freq[static_cast<size_t>(i)] =
                    1.0 / std::pow(eff_base, (2.0 * static_cast<double>(i)) / static_cast<double>(rotary_dim));
            }
        } else {
            for (int i = 0; i < half; ++i) {
                inv_freq[static_cast<size_t>(i)] =
                    1.0 / std::pow(base_theta, (2.0 * static_cast<double>(i)) / static_cast<double>(rotary_dim));
            }
        }

        if (eff_kind == GenericRopeScalingKind::kLinear && factor > 1.0) {
            for (int i = 0; i < half; ++i) {
                inv_freq[static_cast<size_t>(i)] /= factor;
            }
        } else if (eff_kind == GenericRopeScalingKind::kLlama3 && factor > 1.0) {
            const double orig = (rope_orig_max_pos > 0) ? static_cast<double>(rope_orig_max_pos) : 8192.0;
            const double low_f  = (rope_low_freq_factor  > 0.0) ? rope_low_freq_factor  : 1.0;
            const double high_f = (rope_high_freq_factor > low_f) ? rope_high_freq_factor : (low_f + 1.0);
            const double low_wavelen  = orig / low_f;
            const double high_wavelen = orig / high_f;
            for (int i = 0; i < half; ++i) {
                const double f0 = inv_freq[static_cast<size_t>(i)];
                const double wavelen = (2.0 * kPi) / f0;
                if (wavelen < high_wavelen) {
                    inv_freq[static_cast<size_t>(i)] = f0;
                } else if (wavelen > low_wavelen) {
                    inv_freq[static_cast<size_t>(i)] = f0 / factor;
                } else {
                    const double smooth = (orig / wavelen - low_f) / (high_f - low_f);
                    inv_freq[static_cast<size_t>(i)] = (1.0 - smooth) * (f0 / factor) + smooth * f0;
                }
            }
        } else if (eff_kind == GenericRopeScalingKind::kYarn && factor > 1.0) {
            const double orig = (rope_orig_max_pos > 0) ? static_cast<double>(rope_orig_max_pos) : 32768.0;
            const double bf   = (yarn_beta_fast > 0.0) ? yarn_beta_fast : 32.0;
            const double bs   = (yarn_beta_slow > 0.0) ? yarn_beta_slow : 1.0;
            auto find_correction_dim = [&](double num_rotations) -> double {
                return (static_cast<double>(rotary_dim) *
                        std::log(orig / (num_rotations * 2.0 * kPi))) /
                       (2.0 * std::log(base_theta));
            };
            const double low  = std::max(std::floor(find_correction_dim(bf)), 0.0);
            const double high = std::min(std::ceil(find_correction_dim(bs)), static_cast<double>(rotary_dim - 1));
            const double denom = std::max(high - low, 1.0e-3);
            for (int i = 0; i < half; ++i) {
                const double f0 = inv_freq[static_cast<size_t>(i)];
                const double ramp = std::clamp((static_cast<double>(i) - low) / denom, 0.0, 1.0);
                const double smooth = 1.0 - ramp;
                inv_freq[static_cast<size_t>(i)] = (f0 / factor) * (1.0 - smooth) + f0 * smooth;
            }
            if (yarn_attn_factor > 0.0 && std::fabs(yarn_attn_factor - 1.0) > 1.0e-9) {
                attn_factor = yarn_attn_factor;
            } else {
                const double ms = (yarn_mscale > 0.0) ? yarn_mscale : 1.0;
                attn_factor = 0.1 * ms * std::log(factor) + 1.0;
            }
        }

        out_cos_sin.resize(static_cast<size_t>(max_pos) * static_cast<size_t>(rotary_dim));
        for (int p = 0; p < max_pos; ++p) {
            float* row = out_cos_sin.data() + static_cast<size_t>(p) * static_cast<size_t>(rotary_dim);
            const double dp = static_cast<double>(p);
            for (int i = 0; i < half; ++i) {
                const double ang = dp * inv_freq[static_cast<size_t>(i)];
                row[i]        = static_cast<float>(std::cos(ang) * attn_factor);
                row[half + i] = static_cast<float>(std::sin(ang) * attn_factor);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Pure-CPU KV & VRAM Sizing Formulas (PP x TP x EP Aware!)
    // ------------------------------------------------------------------------

    size_t kv_bytes_per_token(int tp_size, int pp_size, bool kv_quant, int num_layers) const noexcept {
        const int tp = (tp_size > 0) ? tp_size : 1;
        const int pp = (pp_size > 0) ? pp_size : 1;
        const int kvh_l = local_kv_heads(tp);
        const size_t row_b = static_cast<size_t>(std_kv_row_bytes(head_dim, kv_quant));
        // Separate K and V caches per layer
        const size_t per_layer_tok_b = 2ULL * static_cast<size_t>(kvh_l) * row_b;

        size_t max_stage_b = 0;
        for (int s = 0; s < pp; ++s) {
            const int cnt = detail::generic_stage_layer_count(num_layers, pp, s);
            const size_t sb = static_cast<size_t>(cnt) * per_layer_tok_b;
            if (sb > max_stage_b) max_stage_b = sb;
        }
        return max_stage_b;
    }

    size_t kv_bytes_per_block(int tp_size, int pp_size, bool kv_quant, int num_layers) const noexcept {
        return kv_bytes_per_token(tp_size, pp_size, kv_quant, num_layers) *
               static_cast<size_t>(kKvBlockSize);
    }

    size_t extra_arena_bytes(int tp_size, int ep_size, int hidden_size,
                             int max_toks, int max_dec_toks, int max_seq_len) const noexcept {
        const int tp = (tp_size > 0) ? tp_size : 1;
        const bool ep_active = (ep_size > 1 && ep_size == tp);
        const size_t T   = static_cast<size_t>(std::max(max_toks, 64));
        const size_t TD  = static_cast<size_t>(std::max(max_dec_toks, 64));
        const size_t H   = static_cast<size_t>(std::max(hidden_size, 64));
        const size_t QHL = static_cast<size_t>(local_q_heads(tp));
        const size_t HD  = static_cast<size_t>(std::max(head_dim, 64));
        const size_t QKVR = static_cast<size_t>(local_qkv_rows(tp));
        const size_t split_slots = std::max<size_t>(TD * static_cast<size_t>(16), T);

        const size_t dense_il = static_cast<size_t>(
            (intermediate_size > 0) ? std::max(1, (intermediate_size + tp - 1) / tp) : 0);
        const size_t sh_il = static_cast<size_t>(
            (shared_expert_intermediate_size > 0) ? std::max(1, (shared_expert_intermediate_size + tp - 1) / tp) : 0);
        const size_t max_ffn_il = std::max(dense_il, sh_il);

        const size_t moe_il = is_moe
            ? static_cast<size_t>(ep_active
                ? std::max(moe_intermediate_size, 1)
                : std::max(1, (moe_intermediate_size + tp - 1) / tp))
            : 0ULL;
        const size_t topk = is_moe ? static_cast<size_t>(std::max(num_experts_per_tok, 1)) : 0ULL;
        const size_t nexp = is_moe ? static_cast<size_t>(std::max(num_local_experts, 1)) : 0ULL;
        const size_t max_tiles = is_moe
            ? std::max<size_t>((T * topk + static_cast<size_t>(31)) / static_cast<size_t>(32) + nexp,
                               TD * topk + nexp)
            : 0ULL;

        const size_t max_pos = static_cast<size_t>(std::max(max_seq_len + 256, 32768));
        const size_t rope_elems = (rotary_dim > 0) ? (max_pos * static_cast<size_t>(rotary_dim)) : 0ULL;

        size_t off = 0;
        auto add = [&](size_t bytes) {
            off = detail::generic_align_up(off, 256);
            off += std::max<size_t>(bytes, 256);
        };

        add(T * H * 2);                                    // h_cur
        add(T * H * 2);                                    // h_norm
        add(T * H * 2);                                    // sublayer_out
        add(T * H * 2);                                    // ar_out / post_norm_tmp
        add(T * QKVR * 2);                                 // attn_qkv
        add(T * QHL * HD * 2);                             // attn_q
        add(T * QHL * HD * 2);                             // attn_out
        add(split_slots * QHL * sizeof(float));            // attn_split_m
        add(split_slots * QHL * sizeof(float));            // attn_split_l
        add(split_slots * QHL * HD * sizeof(float));       // attn_split_o

        if (max_ffn_il > 0) {
            add(T * 2 * max_ffn_il * 2);                   // ffn_gate_up
            add(T * max_ffn_il * 2);                       // ffn_inter
        }
        if (is_moe) {
            add(T * H * sizeof(float));                    // moe_out_f32
            if (sh_il > 0) add(T * H * 2);                 // shared_out
            add(T * topk * sizeof(int32_t));               // topk_ids
            add(T * topk * sizeof(int32_t));               // ep_local_topk_ids
            add(T * topk * sizeof(float));                 // topk_weights
            add(T * topk * moe_il * 2);                    // moe_inter
            add(nexp * sizeof(int32_t));                   // moe_exp_cnt
            add((nexp + 1) * sizeof(int32_t));             // moe_exp_off
            add(T * topk * sizeof(int32_t));               // moe_sorted
            add(max_tiles * sizeof(int32_t));              // moe_tile_exp
            add(max_tiles * sizeof(int32_t));              // moe_tile_st
            add(max_tiles * sizeof(int32_t));              // moe_tile_cnt
            add(sizeof(int32_t));                          // moe_num_tiles
        }
        if (rope_elems > 0) {
            add(rope_elems * sizeof(float));               // cos_sin_global
            if (has_dual_rope_tables()) {
                add(rope_elems * sizeof(float));           // cos_sin_local
            }
        }
        return detail::generic_align_up(off, 4096);
    }

    size_t estimate_non_kv_vram_bytes(
        int tp_size, int pp_size, int ep_size,
        int vocab_size, int hidden_size, int num_layers,
        int max_batch_size, int max_batched_tokens, int prefill_chunk_size,
        int max_seq_len) const noexcept
    {
        constexpr size_t kMiB = 1024ULL * 1024ULL;
        const int tp = (tp_size > 0) ? tp_size : 1;
        const int pp = (pp_size > 0) ? pp_size : 1;
        const bool ep_active = (ep_size > 1 && ep_size == tp);

        const size_t H   = static_cast<size_t>(std::max(hidden_size, 1));
        const size_t V   = static_cast<size_t>(std::max(vocab_size, 1));
        const size_t QHL = static_cast<size_t>(local_q_heads(tp));
        const size_t KVHL = static_cast<size_t>(local_kv_heads(tp));
        const size_t HD  = static_cast<size_t>(std::max(head_dim, 1));

        // Bytes per weight element for dense linear layers (1.03125 B for FP8/MXFP8, 2 B for BF16)
        const double dense_bpw = (weight_quant == GenericWeightQuantKind::kFP8Block128) ? 1.035 : 2.0;
        const double moe_bpw = (moe_weight_quant == GenericWeightQuantKind::kMXFP4)       ? 0.535
                             : (moe_weight_quant == GenericWeightQuantKind::kFP8Block128) ? 1.035
                                                                                          : 2.0;

        // Attention weights per layer per TP rank: QKV + O + norms/biases
        const size_t attn_elems = (QHL + 2 * KVHL) * HD * H + H * (QHL * HD);
        const size_t attn_layer_b = static_cast<size_t>(static_cast<double>(attn_elems) * dense_bpw) +
                                    static_cast<size_t>(4 * H * 2);

        // Dense FFN weights per layer per TP rank
        const size_t dense_il = static_cast<size_t>((intermediate_size > 0) ? std::max(1, intermediate_size / tp) : 0);
        const size_t dense_ffn_b = static_cast<size_t>(static_cast<double>(3ULL * dense_il * H) * dense_bpw);

        // MoE weights per layer per rank (handles both TP-sharded and EP-sharded experts!)
        const size_t local_e = is_moe
            ? static_cast<size_t>(detail::generic_ep_local_count(num_local_experts, ep_active ? ep_size : 1, 0))
            : 0ULL;
        const size_t moe_il = is_moe
            ? static_cast<size_t>(ep_active ? moe_intermediate_size : std::max(1, moe_intermediate_size / tp))
            : 0ULL;
        const size_t sh_il = (shared_expert_intermediate_size > 0)
            ? static_cast<size_t>(std::max(1, shared_expert_intermediate_size / tp))
            : 0ULL;
        const size_t moe_ffn_b = is_moe
            ? (static_cast<size_t>(static_cast<double>(local_e * 3ULL * moe_il * H) * moe_bpw) +
               static_cast<size_t>(num_local_experts) * H * 2ULL +
               static_cast<size_t>(static_cast<double>(3ULL * sh_il * H) * dense_bpw))
            : 0ULL;

        const size_t embed_b   = V * H * 2ULL;
        const size_t lm_head_b = (tie_word_embeddings && tp == 1 && pp == 1)
            ? 0ULL // aliased directly to embed_tokens on single-rank tied models!
            : ((V / static_cast<size_t>(tp)) * H * 2ULL);

        const int max_reqs = std::max(max_batch_size, 1);
        const int max_dec  = std::max(max_reqs * (kMaxSpecK + 1), kRingMinRows);
        const int max_toks = std::max({max_batched_tokens, prefill_chunk_size, max_dec, kRingMinRows});
        const size_t arena_b = extra_arena_bytes(tp, ep_size, hidden_size, max_toks, max_dec, max_seq_len);
        const size_t runtime_overhead_b = 512ULL * kMiB + static_cast<size_t>(max_dec) * (V / static_cast<size_t>(tp)) * 4ULL;

        size_t max_stage_vram = 0;
        for (int s = 0; s < pp; ++s) {
            const int start = detail::generic_stage_layer_start(num_layers, pp, s);
            const int cnt   = detail::generic_stage_layer_count(num_layers, pp, s);
            size_t stage_w  = 0;
            for (int l = start; l < start + cnt; ++l) {
                stage_w += attn_layer_b + (is_moe_layer(l) ? moe_ffn_b : dense_ffn_b);
            }
            if (s == 0)      stage_w += embed_b;
            if (s == pp - 1) stage_w += lm_head_b + H * 2ULL;
            const size_t total_s = stage_w + arena_b + runtime_overhead_b;
            if (total_s > max_stage_vram) max_stage_vram = total_s;
        }
        return max_stage_vram;
    }
};

// ============================================================================
// Auto-Detection Predicate for Standard Open-Weight Transformer Families
// ============================================================================

inline bool is_supported_generic_transformer(std::string_view model_type,
                                             std::string_view arch0) noexcept {
    const std::string mt = detail::to_lower_ascii(model_type);
    const std::string ar = detail::to_lower_ascii(arch0);

    // Exclude bespoke sybila_core architectures handled by dedicated backends
    if (mt.find("qwen4") != std::string::npos || ar.find("qwen4") != std::string::npos) return false;
    if (mt.find("deepseek_v41") != std::string::npos || ar.find("deepseekv41") != std::string::npos) return false;
    if (mt.find("nemochonk") != std::string::npos || ar.find("mistrallarge5") != std::string::npos) return false;

    static constexpr const char* kModelTypes[] = {
        "llama", "llama4", "llama4_text",
        "qwen2", "qwen2_moe", "qwen3", "qwen3_moe",
        "mistral", "mixtral",
        "gemma2", "gemma3", "gemma3_text",
    };
    for (const char* k : kModelTypes) {
        if (mt == k) return true;
    }

    static constexpr const char* kArchSubstrs[] = {
        "llamaforcausallm", "llama4for",
        "qwen2forcausallm", "qwen2moeforcausallm",
        "qwen3forcausallm", "qwen3moeforcausallm",
        "mistralforcausallm", "mixtralforcausallm",
        "gemma2forcausallm", "gemma3for",
    };
    for (const char* k : kArchSubstrs) {
        if (ar.find(k) != std::string::npos) return true;
    }
    return false;
}

// ============================================================================
// Unified HuggingFace `config.json` Parser for GenericTransformerArch
//
// Signature:
//   parse_generic_transformer_config(const json::JsonValue& root,
//                                    ModelManifest& m,
//                                    GenericTransformerParams& out,
//                                    std::string* err = nullptr)
//
// Implemented as a dependent template default so `sybila/config.hpp` can safely
// include `sybila/generic_transformer.hpp` BEFORE `struct ModelManifest` is
// complete, while callers invoke it identically with zero template arguments!
// ============================================================================

template <typename ManifestT = ModelManifest, typename JsonT = json::JsonValue>
inline bool parse_generic_transformer_config(
    const JsonT& root,
    ManifestT& m,
    GenericTransformerParams& out,
    std::string* err = nullptr)
{
    if (!root.is_object()) {
        if (err) *err = "GenericTransformer config root is not a JSON object";
        return false;
    }

    out = GenericTransformerParams{};

    // Extract top-level architecture & model_type
    std::string root_mtype;
    if (const auto* v = root.get("model_type"); v && v->is_string()) {
        root_mtype = v->as_string();
    }
    std::string arch0;
    if (const auto* archs = root.get("architectures");
        archs && archs->is_array() && !archs->aval.empty() && archs->aval[0].is_string()) {
        arch0 = archs->aval[0].as_string();
    }

    // Unwrap nested `text_config` for VL-wrapped models (Gemma3ForConditionalGeneration, Llama4)
    const JsonT* tc_ptr = root.get("text_config");
    const bool has_text_cfg = (tc_ptr != nullptr && tc_ptr->is_object());
    const JsonT& tc = has_text_cfg ? *tc_ptr : root;
    out.is_vl_wrapped = has_text_cfg;

    std::string tc_mtype = root_mtype;
    if (const auto* v = tc.get("model_type"); v && v->is_string() && !v->as_string().empty()) {
        tc_mtype = v->as_string();
    }

    const std::string mt_lo = detail::to_lower_ascii(tc_mtype);
    const std::string rm_lo = detail::to_lower_ascii(root_mtype);
    const std::string ar_lo = detail::to_lower_ascii(arch0);

    // Helper: lookup key in text_config first, then root
    auto get_cfg = [&](const std::string& key) -> const JsonT* {
        if (const auto* v = tc.get(key)) return v;
        return has_text_cfg ? root.get(key) : nullptr;
    };

    // Detect subfamily
    if (mt_lo == "gemma3" || mt_lo == "gemma3_text" || rm_lo == "gemma3" ||
        ar_lo.find("gemma3") != std::string::npos) {
        out.subfamily = GenericSubFamily::kGemma3;
    } else if (mt_lo == "gemma2" || ar_lo.find("gemma2") != std::string::npos) {
        out.subfamily = GenericSubFamily::kGemma2;
    } else if (mt_lo == "qwen3_moe" || ar_lo.find("qwen3moe") != std::string::npos) {
        out.subfamily = GenericSubFamily::kQwen3Moe;
    } else if (mt_lo == "qwen3" || ar_lo.find("qwen3") != std::string::npos) {
        out.subfamily = GenericSubFamily::kQwen3;
    } else if (mt_lo == "qwen2_moe" || ar_lo.find("qwen2moe") != std::string::npos) {
        out.subfamily = GenericSubFamily::kQwen2Moe;
    } else if (mt_lo == "qwen2" || ar_lo.find("qwen2") != std::string::npos) {
        out.subfamily = GenericSubFamily::kQwen2;
    } else if (mt_lo == "mixtral" || ar_lo.find("mixtral") != std::string::npos) {
        out.subfamily = GenericSubFamily::kMixtral;
    } else if (mt_lo == "mistral" || ar_lo.find("mistral") != std::string::npos) {
        out.subfamily = GenericSubFamily::kMistral;
    } else if (mt_lo == "llama4" || mt_lo == "llama4_text" || rm_lo == "llama4" ||
               ar_lo.find("llama4") != std::string::npos) {
        out.subfamily = GenericSubFamily::kLlama4;
    } else if (mt_lo == "llama" || ar_lo.find("llama") != std::string::npos) {
        out.subfamily = GenericSubFamily::kLlama;
    } else {
        // Generic fallback: still allow explicit standard HF transformer configs with core fields
        const bool has_core = (get_cfg("hidden_size") != nullptr) &&
                              (get_cfg("num_hidden_layers") != nullptr) &&
                              (get_cfg("num_attention_heads") != nullptr) &&
                              (get_cfg("vocab_size") != nullptr);
        if (!has_core) {
            if (err) {
                *err = "Unsupported or incomplete GenericTransformer config (model_type='" +
                       tc_mtype + "', arch='" + arch0 + "')";
            }
            return false;
        }
        out.subfamily = GenericSubFamily::kGenericDense;
    }

    // Apply subfamily architectural defaults BEFORE reading explicit JSON overrides
    out.rms_norm_eps          = 1.0e-5f;
    out.rope_theta            = 10000.0;
    out.use_gemma_norm        = false;
    out.has_post_sublayer_norms = false;
    out.use_qk_norm           = false;
    out.qkv_bias              = false;
    out.o_proj_bias           = false;
    out.scale_embeddings      = false;
    out.hidden_act            = GenericActKind::kSwiGLU;
    out.geglu_approx_tanh     = true;
    out.norm_topk_prob        = true;
    out.moe_naming            = GenericMoeNamingKind::kMlpExperts;

    switch (out.subfamily) {
        case GenericSubFamily::kLlama:
            out.rms_norm_eps = 1.0e-5f;
            out.rope_theta   = 10000.0;
            break;
        case GenericSubFamily::kLlama4:
            out.rms_norm_eps = 1.0e-5f;
            out.rope_theta   = 500000.0;
            out.use_qk_norm  = true;
            break;
        case GenericSubFamily::kQwen2:
            out.rms_norm_eps = 1.0e-6f;
            out.rope_theta   = 1000000.0;
            out.qkv_bias     = true;
            break;
        case GenericSubFamily::kQwen2Moe:
            out.rms_norm_eps           = 1.0e-6f;
            out.rope_theta             = 1000000.0;
            out.qkv_bias               = true;
            out.is_moe                 = true;
            out.has_shared_expert_gate = true;
            out.norm_topk_prob         = false; // Qwen2-MoE defaults norm_topk_prob=false unless set true
            break;
        case GenericSubFamily::kQwen3:
            out.rms_norm_eps = 1.0e-6f;
            out.rope_theta   = 1000000.0;
            out.use_qk_norm  = true;
            out.qkv_bias     = false;
            break;
        case GenericSubFamily::kQwen3Moe:
            out.rms_norm_eps   = 1.0e-6f;
            out.rope_theta     = 1000000.0;
            out.use_qk_norm    = true;
            out.qkv_bias       = false;
            out.is_moe         = true;
            out.norm_topk_prob = true;
            break;
        case GenericSubFamily::kMistral:
            out.rms_norm_eps = 1.0e-5f;
            out.rope_theta   = 10000.0;
            break;
        case GenericSubFamily::kMixtral:
            out.rms_norm_eps   = 1.0e-5f;
            out.rope_theta     = 1000000.0;
            out.is_moe         = true;
            out.norm_topk_prob = true;
            out.moe_naming     = GenericMoeNamingKind::kBlockSparseMoe;
            break;
        case GenericSubFamily::kGemma2:
            out.rms_norm_eps            = 1.0e-6f;
            out.rope_theta              = 10000.0;
            out.use_gemma_norm          = true;
            out.has_post_sublayer_norms = true;
            out.scale_embeddings        = true;
            out.tie_word_embeddings     = true;
            out.hidden_act              = GenericActKind::kGeGLU;
            out.geglu_approx_tanh       = true;
            out.sliding_window_pattern  = 2;
            break;
        case GenericSubFamily::kGemma3:
            out.rms_norm_eps            = 1.0e-6f;
            out.rope_theta              = 1000000.0;
            out.rope_local_theta        = 10000.0;
            out.use_gemma_norm          = true;
            out.has_post_sublayer_norms = true;
            out.use_qk_norm             = true;
            out.scale_embeddings        = true;
            out.tie_word_embeddings     = true;
            out.hidden_act              = GenericActKind::kGeGLU;
            out.geglu_approx_tanh       = true;
            out.sliding_window_pattern  = 6;
            break;
        default:
            break;
    }

    // Core ModelManifest fields
    m.family               = generic_model_family_enum<decltype(m.family)>();
    m.tokenizer_kind       = TokenizerKind::kHfBpe;
    m.residual_kind        = ResidualKind::kStandard;
    m.spec_mode            = SpecMode::kNone;
    m.arch_name            = !arch0.empty() ? arch0 : "GenericTransformerForCausalLM";
    m.model_type           = !tc_mtype.empty() ? tc_mtype : generic_subfamily_name(out.subfamily);
    m.unemb_logits_in_fp32 = true;
    m.has_vision           = has_text_cfg ||
                             (root.get("vision_config") != nullptr && root.get("vision_config")->is_object());

    if (const auto* v = get_cfg("vocab_size"))              m.vocab_size = v->as_int(0);
    if (const auto* v = get_cfg("hidden_size"))             m.hidden_size = v->as_int(0);
    if (const auto* v = get_cfg("num_hidden_layers"))       m.num_layers = v->as_int(0);
    m.num_blocks = m.num_layers;
    if (const auto* v = get_cfg("max_position_embeddings")) {
        m.max_position_embeddings = v->as_int(8192);
    } else {
        m.max_position_embeddings = 8192;
    }

    if (const auto* v = get_cfg("rms_norm_eps")) {
        out.rms_norm_eps = v->as_float(out.rms_norm_eps);
    }
    m.rms_norm_eps = out.rms_norm_eps;

    // Special token IDs (handle single int or array of ints for eos_token_id)
    if (const auto* v = get_cfg("bos_token_id"); v && v->is_number()) m.bos_token_id = v->as_int(-1);
    if (const auto* v = get_cfg("pad_token_id"); v && v->is_number()) m.pad_token_id = v->as_int(-1);
    m.eos_token_ids.clear();
    auto push_eos = [&](int32_t id) {
        if (id < 0) return;
        for (int32_t x : m.eos_token_ids) {
            if (x == id) return;
        }
        m.eos_token_ids.push_back(id);
    };
    if (const auto* v = get_cfg("eos_token_id")) {
        if (v->is_array()) {
            for (const auto& item : v->aval) {
                if (item.is_number()) push_eos(item.as_int(-1));
            }
            if (!m.eos_token_ids.empty()) m.eos_token_id = m.eos_token_ids[0];
        } else if (v->is_number()) {
            m.eos_token_id = v->as_int(-1);
            push_eos(m.eos_token_id);
        }
    }

    if (const auto* v = get_cfg("tie_word_embeddings"); v && v->is_bool()) {
        out.tie_word_embeddings = v->as_bool(out.tie_word_embeddings);
    }
    m.tied_embeddings = out.tie_word_embeddings;

    if (out.scale_embeddings && m.hidden_size > 0) {
        out.embed_scale = std::sqrt(static_cast<float>(m.hidden_size));
    } else {
        out.embed_scale = 1.0f;
    }

    // Attention geometry
    if (const auto* v = get_cfg("num_attention_heads")) {
        out.num_attention_heads = v->as_int(0);
    } else {
        out.num_attention_heads = 0;
    }
    if (const auto* v = get_cfg("num_key_value_heads"); v && v->is_number()) {
        out.num_key_value_heads = v->as_int(out.num_attention_heads);
    } else {
        out.num_key_value_heads = out.num_attention_heads;
    }
    if (const auto* v = get_cfg("head_dim"); v && v->is_number() && v->as_int(0) > 0) {
        out.head_dim = v->as_int(0);
    } else if (out.num_attention_heads > 0 && m.hidden_size > 0) {
        out.head_dim = m.hidden_size / out.num_attention_heads;
    } else {
        out.head_dim = 0;
    }

    if (const auto* v = get_cfg("query_pre_attn_scalar"); v && v->is_number() && v->as_float(0.0f) > 0.0f) {
        out.query_pre_attn_scalar = v->as_float(0.0f);
    }
    out.attn_scale = out.effective_attn_scale();

    if (const auto* v = get_cfg("attention_bias"); v && v->is_bool()) {
        out.qkv_bias    = v->as_bool(out.qkv_bias);
        out.o_proj_bias = v->as_bool(false);
    }
    if (const auto* v = get_cfg("qkv_bias"); v && v->is_bool()) {
        out.qkv_bias = v->as_bool(out.qkv_bias);
    }
    if (const auto* v = get_cfg("use_qk_norm"); v && v->is_bool()) {
        out.use_qk_norm = v->as_bool(out.use_qk_norm);
    }
    if (const auto* v = get_cfg("attn_logit_softcapping"); v && v->is_number()) {
        out.attn_logit_softcapping = std::max(0.0f, v->as_float(0.0f));
    }
    if (const auto* v = get_cfg("final_logit_softcapping"); v && v->is_number()) {
        out.final_logit_softcapping = std::max(0.0f, v->as_float(0.0f));
    }

    // Sliding window attention
    if (const auto* v = get_cfg("sliding_window"); v && v->is_number() && v->as_int(0) > 0) {
        out.sliding_window = v->as_int(0);
        // Mistral / Mixtral / Gemma2 / Gemma3 enable SWA automatically when sliding_window > 0;
        // Qwen2 gates SWA behind explicit `use_sliding_window: true`.
        if (out.subfamily != GenericSubFamily::kQwen2 && out.subfamily != GenericSubFamily::kQwen2Moe) {
            out.use_sliding_window = true;
        }
    }
    if (const auto* v = get_cfg("use_sliding_window"); v && v->is_bool()) {
        out.use_sliding_window = v->as_bool(out.use_sliding_window);
    }
    if (const auto* v = get_cfg("sliding_window_pattern"); v && v->is_number() && v->as_int(0) > 0) {
        out.sliding_window_pattern = v->as_int(0);
    }
    if (const auto* v = get_cfg("max_window_layers"); v && v->is_number() && v->as_int(0) > 0) {
        out.max_window_layers = v->as_int(0);
    }

    // Explicit `layer_types` array (Gemma 3 / HF 4.50+ style: "sliding_attention" vs "full_attention")
    out.layer_sliding_window.assign(static_cast<size_t>(std::max(m.num_layers, 0)), 0);
    if (const auto* lt = get_cfg("layer_types"); lt && lt->is_array() && !lt->aval.empty()) {
        for (int l = 0; l < m.num_layers && static_cast<size_t>(l) < lt->aval.size(); ++l) {
            const std::string s = detail::to_lower_ascii(lt->aval[static_cast<size_t>(l)].as_string());
            if (s.find("sliding") != std::string::npos && out.sliding_window > 0) {
                out.layer_sliding_window[static_cast<size_t>(l)] = out.sliding_window;
                out.use_sliding_window = true;
            } else {
                out.layer_sliding_window[static_cast<size_t>(l)] = 0;
            }
        }
    } else if (out.use_sliding_window && out.sliding_window > 0) {
        for (int l = 0; l < m.num_layers; ++l) {
            int w = out.sliding_window;
            if (out.sliding_window_pattern == 2) {
                w = ((l & 1) == 0) ? out.sliding_window : 0;
            } else if (out.sliding_window_pattern > 2) {
                w = (((l + 1) % out.sliding_window_pattern) == 0) ? 0 : out.sliding_window;
            } else if (out.max_window_layers > 0) {
                w = (l >= out.max_window_layers) ? out.sliding_window : 0;
            }
            out.layer_sliding_window[static_cast<size_t>(l)] = w;
        }
    }

    // RoPE parameters & scaling
    if (const auto* v = get_cfg("rope_theta"); v && v->is_number() && v->as_double(0.0) > 0.0) {
        out.rope_theta = v->as_double(out.rope_theta);
    }
    if (const auto* rp = get_cfg("rope_parameters"); rp && rp->is_object()) {
        if (const auto* v = rp->get("rope_theta"); v && v->is_number() && v->as_double(0.0) > 0.0) {
            out.rope_theta = v->as_double(out.rope_theta);
        }
    }
    if (const auto* v = get_cfg("rope_local_base_freq"); v && v->is_number() && v->as_double(0.0) > 0.0) {
        out.rope_local_theta = v->as_double(out.rope_local_theta);
    }
    m.rope_theta = static_cast<float>(out.rope_theta);

    if (const auto* v = get_cfg("partial_rotary_factor"); v && v->is_number()) {
        out.partial_rotary_factor = std::clamp(v->as_float(1.0f), 0.0f, 1.0f);
    }
    out.rotary_dim = static_cast<int>(std::lround(static_cast<double>(out.head_dim) * out.partial_rotary_factor));
    out.rotary_dim &= ~1; // ensure even
    if (out.rotary_dim > out.head_dim) out.rotary_dim = out.head_dim & ~1;

    if (const auto* rs = get_cfg("rope_scaling"); rs && rs->is_object()) {
        std::string rtype;
        if (const auto* v = rs->get("rope_type"); v && v->is_string()) rtype = detail::to_lower_ascii(v->as_string());
        else if (const auto* v2 = rs->get("type"); v2 && v2->is_string()) rtype = detail::to_lower_ascii(v2->as_string());

        if (rtype == "llama3")       out.rope_scaling_kind = GenericRopeScalingKind::kLlama3;
        else if (rtype == "yarn")    out.rope_scaling_kind = GenericRopeScalingKind::kYarn;
        else if (rtype == "linear")  out.rope_scaling_kind = GenericRopeScalingKind::kLinear;
        else if (rtype == "dynamic") out.rope_scaling_kind = GenericRopeScalingKind::kDynamicNtk;
        else                         out.rope_scaling_kind = GenericRopeScalingKind::kNone;

        if (const auto* v = rs->get("factor"); v && v->is_number()) {
            out.rope_scaling_factor = v->as_double(1.0);
        }
        if (const auto* v = rs->get("low_freq_factor"); v && v->is_number()) {
            out.rope_low_freq_factor = v->as_double(1.0);
        }
        if (const auto* v = rs->get("high_freq_factor"); v && v->is_number()) {
            out.rope_high_freq_factor = v->as_double(4.0);
        }
        if (const auto* v = rs->get("original_max_position_embeddings"); v && v->is_number()) {
            out.rope_orig_max_pos = v->as_int(8192);
        }
        if (const auto* v = rs->get("beta_fast"); v && v->is_number()) {
            out.yarn_beta_fast = v->as_double(32.0);
        }
        if (const auto* v = rs->get("beta_slow"); v && v->is_number()) {
            out.yarn_beta_slow = v->as_double(1.0);
        }
        if (const auto* v = rs->get("mscale"); v && v->is_number()) {
            out.yarn_mscale = v->as_double(1.0);
        }
        if (const auto* v = rs->get("mscale_all_dim"); v && v->is_number()) {
            out.yarn_mscale_all_dim = v->as_double(0.0);
        }
        if (const auto* v = rs->get("attention_factor"); v && v->is_number() && v->as_double(0.0) > 0.0) {
            out.yarn_attn_factor = v->as_double(1.0);
        }
    }

    // Activation function (hidden_act / hidden_activation)
    std::string act_str;
    if (const auto* v = get_cfg("hidden_activation"); v && v->is_string()) {
        act_str = detail::to_lower_ascii(v->as_string());
    } else if (const auto* v2 = get_cfg("hidden_act"); v2 && v2->is_string()) {
        act_str = detail::to_lower_ascii(v2->as_string());
    }
    if (!act_str.empty()) {
        if (act_str.find("gelu") != std::string::npos) {
            out.hidden_act        = GenericActKind::kGeGLU;
            out.geglu_approx_tanh = (act_str != "gelu"); // gelu_pytorch_tanh / gelu_new / gelu_fast -> tanh
        } else {
            out.hidden_act = GenericActKind::kSwiGLU;
        }
    }

    // Dense & MoE FFN dimensions
    if (const auto* v = get_cfg("intermediate_size"); v && v->is_number()) {
        out.intermediate_size = v->as_int(0);
    }
    if (const auto* v = get_cfg("num_local_experts"); v && v->is_number() && v->as_int(0) > 0) {
        out.num_local_experts = v->as_int(0);
        out.is_moe = true;
    } else if (const auto* v2 = get_cfg("num_experts"); v2 && v2->is_number() && v2->as_int(0) > 0) {
        out.num_local_experts = v2->as_int(0);
        out.is_moe = true;
    }
    if (const auto* v = get_cfg("num_experts_per_tok"); v && v->is_number() && v->as_int(0) > 0) {
        out.num_experts_per_tok = v->as_int(0);
    }
    if (const auto* v = get_cfg("moe_intermediate_size"); v && v->is_number() && v->as_int(0) > 0) {
        out.moe_intermediate_size = v->as_int(0);
    } else if (out.is_moe && out.intermediate_size > 0) {
        // Mixtral & Llama 4 specify expert width in `intermediate_size`
        out.moe_intermediate_size = out.intermediate_size;
    }
    if (const auto* v = get_cfg("intermediate_size_mlp"); v && v->is_number() && v->as_int(0) > 0) {
        // Llama 4 specifies dense MLP layer width in `intermediate_size_mlp`
        out.intermediate_size = v->as_int(0);
    }
    if (const auto* v = get_cfg("shared_expert_intermediate_size"); v && v->is_number() && v->as_int(0) > 0) {
        out.shared_expert_intermediate_size = v->as_int(0);
    } else if (out.subfamily == GenericSubFamily::kLlama4 && out.is_moe && out.moe_intermediate_size > 0) {
        // Llama 4 MoE layers include 1 shared expert of width `intermediate_size`
        out.shared_expert_intermediate_size = out.moe_intermediate_size;
    }
    if (const auto* v = get_cfg("norm_topk_prob"); v && v->is_bool()) {
        out.norm_topk_prob = v->as_bool(out.norm_topk_prob);
    }
    if (const auto* v = get_cfg("routed_scaling_factor"); v && v->is_number() && v->as_float(0.0f) > 0.0f) {
        out.routed_scaling_factor = v->as_float(1.0f);
    }
    if (const auto* v = get_cfg("decoder_sparse_step"); v && v->is_number() && v->as_int(0) > 0) {
        out.decoder_sparse_step = v->as_int(1);
    } else if (const auto* v2 = get_cfg("interleave_moe_layer_step"); v2 && v2->is_number() && v2->as_int(0) > 0) {
        out.decoder_sparse_step = v2->as_int(1);
    }
    if (const auto* v = get_cfg("mlp_only_layers"); v && v->is_array()) {
        out.mlp_only_layers.clear();
        for (const auto& item : v->aval) {
            if (item.is_number()) out.mlp_only_layers.push_back(item.as_int(-1));
        }
    }
    if (out.is_moe && out.subfamily == GenericSubFamily::kGenericDense) {
        out.subfamily = GenericSubFamily::kGenericMoe;
    }

    // Quantization detection (BF16 / FP8 block-128 / MXFP4)
    if (const auto* qc = get_cfg("quantization_config"); qc && qc->is_object()) {
        if (const auto* qm = qc->get("quant_method"); qm && qm->is_string()) {
            out.quant_method = detail::to_lower_ascii(qm->as_string());
        }
        if (out.quant_method == "fp8" || out.quant_method == "fbgemm_fp8") {
            out.weight_quant     = GenericWeightQuantKind::kFP8Block128;
            out.moe_weight_quant = GenericWeightQuantKind::kFP8Block128;
            if (const auto* wbs = qc->get("weight_block_size"); wbs && wbs->is_array() && !wbs->aval.empty()) {
                out.fp8_block_size = wbs->aval[0].as_int(128);
            }
        } else if (out.quant_method == "mxfp4" || out.quant_method == "quark_mxfp4") {
            out.moe_weight_quant = GenericWeightQuantKind::kMXFP4;
            // Dense projections in MXFP4 MoE checkpoints stay BF16 unless explicitly FP8
            out.weight_quant = GenericWeightQuantKind::kBF16;
        }
    }

    // Strict validation of parsed geometry
    if (m.vocab_size <= 0 || m.hidden_size <= 0 || m.num_layers <= 0) {
        if (err) {
            *err = "Invalid core dimensions (vocab_size=" + std::to_string(m.vocab_size) +
                   ", hidden_size=" + std::to_string(m.hidden_size) +
                   ", num_layers=" + std::to_string(m.num_layers) + ")";
        }
        return false;
    }
    if (out.num_attention_heads <= 0 || out.num_key_value_heads <= 0 ||
        (out.num_attention_heads % out.num_key_value_heads) != 0) {
        if (err) {
            *err = "Invalid GQA heads (num_attention_heads=" + std::to_string(out.num_attention_heads) +
                   ", num_key_value_heads=" + std::to_string(out.num_key_value_heads) + ")";
        }
        return false;
    }
    if (out.head_dim <= 0 || (out.head_dim & 1) != 0 || out.head_dim > 512) {
        if (err) {
            *err = "Invalid head_dim=" + std::to_string(out.head_dim) + " (must be even in [2..512])";
        }
        return false;
    }
    if (out.is_moe) {
        if (out.num_local_experts <= 0 || out.num_experts_per_tok <= 0 ||
            out.num_experts_per_tok > out.num_local_experts || out.moe_intermediate_size <= 0) {
            if (err) {
                *err = "Invalid MoE configuration (experts=" + std::to_string(out.num_local_experts) +
                       ", topk=" + std::to_string(out.num_experts_per_tok) +
                       ", moe_inter=" + std::to_string(out.moe_intermediate_size) + ")";
            }
            return false;
        }
    } else if (out.intermediate_size <= 0) {
        if (err) {
            *err = "Missing or non-positive intermediate_size for dense transformer";
        }
        return false;
    }

    return true;
}

} // namespace sybila
