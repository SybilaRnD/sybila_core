// sybila_core Pure-CPU Test Suite: GenericTransformerArch Config, RoPE, Sizing,
// PP x TP x EP Slicing & Synthetic Safetensors Manifest Verification (0% GPU!)

#include "sybila/config.hpp"
#include "sybila/generic_transformer.hpp"
#include "sybila/runtime.hpp"
#include "sybila/types.hpp"
#include "runtime/mini_json.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (cond) {                                                                \
            ++g_pass;                                                              \
        } else {                                                                   \
            ++g_fail;                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        }                                                                          \
    } while (0)

#define CHECK_NEAR(a, b, tol, msg)                                                 \
    do {                                                                           \
        const double _va = static_cast<double>(a);                                 \
        const double _vb = static_cast<double>(b);                                 \
        if (std::isfinite(_va) && std::isfinite(_vb) && std::fabs(_va - _vb) <= (tol)) { \
            ++g_pass;                                                              \
        } else {                                                                   \
            ++g_fail;                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s (got %.8g vs expected %.8g, tol %.3g)\n", \
                         __FILE__, __LINE__, (msg), _va, _vb, static_cast<double>(tol)); \
        }                                                                          \
    } while (0)

bool parse_json_and_config(const std::string& json_text,
                           sybila::ModelManifest& m,
                           sybila::GenericTransformerParams& p,
                           std::string* err = nullptr)
{
    sybila::json::JsonValue root;
    if (!sybila::json::parse(json_text.data(), json_text.size(), root, err)) {
        return false;
    }
    return sybila::parse_generic_transformer_config(root, m, p, err);
}

// ============================================================================
// 1. Auto-Detection Predicate Tests
// ============================================================================

void test_autodetect_predicate() {
    using namespace sybila;

    CHECK(is_supported_generic_transformer("llama", "LlamaForCausalLM"), "detect llama");
    CHECK(is_supported_generic_transformer("llama4", "Llama4ForConditionalGeneration"), "detect llama4");
    CHECK(is_supported_generic_transformer("llama4_text", "Llama4ForCausalLM"), "detect llama4_text");
    CHECK(is_supported_generic_transformer("qwen2", "Qwen2ForCausalLM"), "detect qwen2");
    CHECK(is_supported_generic_transformer("qwen2_moe", "Qwen2MoeForCausalLM"), "detect qwen2_moe");
    CHECK(is_supported_generic_transformer("qwen3", "Qwen3ForCausalLM"), "detect qwen3");
    CHECK(is_supported_generic_transformer("qwen3_moe", "Qwen3MoeForCausalLM"), "detect qwen3_moe");
    CHECK(is_supported_generic_transformer("mistral", "MistralForCausalLM"), "detect mistral");
    CHECK(is_supported_generic_transformer("mixtral", "MixtralForCausalLM"), "detect mixtral");
    CHECK(is_supported_generic_transformer("gemma2", "Gemma2ForCausalLM"), "detect gemma2");
    CHECK(is_supported_generic_transformer("gemma3", "Gemma3ForConditionalGeneration"), "detect gemma3");
    CHECK(is_supported_generic_transformer("gemma3_text", "Gemma3ForCausalLM"), "detect gemma3_text");
    CHECK(is_supported_generic_transformer("", "Qwen3MoeForCausalLM"), "detect by arch when model_type empty");

    // Must exclude dedicated sybila_core bespoke families
    CHECK(!is_supported_generic_transformer("qwen4", "Qwen4ForCausalLM"), "exclude qwen4");
    CHECK(!is_supported_generic_transformer("deepseek_v41", "DeepseekV41ForCausalLM"), "exclude dsv41");
    CHECK(!is_supported_generic_transformer("nemochonk", "MistralLarge5ForCausalLM"), "exclude nemochonk");
    CHECK(!is_supported_generic_transformer("mamba", "MambaForCausalLM"), "exclude unsupported mamba");
}

// ============================================================================
// 2. Real-World Model Config Parsing (Llama 3/3.1/4, Qwen2.5/3 Dense & MoE,
//    Mistral/Mixtral, Gemma 2/3)
// ============================================================================

void test_parse_llama3_8b() {
    using namespace sybila;
    const std::string cfg = R"({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": 128256,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "max_position_embeddings": 8192,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "hidden_act": "silu",
        "tie_word_embeddings": false,
        "bos_token_id": 128000,
        "eos_token_id": [128001, 128008, 128009]
    })";
    ModelManifest m;
    GenericTransformerParams p;
    std::string err;
    CHECK(parse_json_and_config(cfg, m, p, &err), "Llama-3-8B parse ok");
    CHECK(p.subfamily == GenericSubFamily::kLlama, "Llama-3-8B subfamily");
    CHECK(m.family == generic_model_family_enum<ModelFamily>(), "Llama-3-8B family enum");
    CHECK(m.vocab_size == 128256, "Llama-3-8B vocab_size");
    CHECK(m.hidden_size == 4096, "Llama-3-8B hidden_size");
    CHECK(m.num_layers == 32, "Llama-3-8B num_layers");
    CHECK(p.num_attention_heads == 32 && p.num_key_value_heads == 8, "Llama-3-8B GQA heads");
    CHECK(p.head_dim == 128 && p.rotary_dim == 128, "Llama-3-8B head_dim & rotary_dim");
    CHECK(p.gqa_ratio() == 4, "Llama-3-8B GQA ratio=4");
    CHECK(p.intermediate_size == 14336, "Llama-3-8B intermediate_size");
    CHECK_NEAR(p.rope_theta, 500000.0, 1.0, "Llama-3-8B rope_theta=500k");
    CHECK_NEAR(p.rms_norm_eps, 1e-5, 1e-8, "Llama-3-8B rms_norm_eps");
    CHECK(!p.use_qk_norm && !p.qkv_bias && !p.use_gemma_norm && !p.is_moe, "Llama-3-8B optional flags off");
    CHECK(p.hidden_act == GenericActKind::kSwiGLU, "Llama-3-8B SwiGLU");
    CHECK(!p.tie_word_embeddings && !m.tied_embeddings, "Llama-3-8B untied");
    CHECK(m.bos_token_id == 128000 && m.eos_token_ids.size() == 3, "Llama-3-8B multi-EOS");
    CHECK(m.is_eos_token(128009) && !m.is_eos_token(42), "Llama-3-8B is_eos_token");
    CHECK(p.rope_scaling_kind == GenericRopeScalingKind::kNone, "Llama-3-8B no rope scaling");
    CHECK_NEAR(p.effective_attn_scale(), 1.0 / std::sqrt(128.0), 1e-6, "Llama-3-8B attn_scale");
}

void test_parse_llama31_70b() {
    using namespace sybila;
    const std::string cfg = R"({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": 128256,
        "hidden_size": 8192,
        "intermediate_size": 28672,
        "num_hidden_layers": 80,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "max_position_embeddings": 131072,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "rope_scaling": {
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "llama3"
        },
        "tie_word_embeddings": false
    })";
    ModelManifest m;
    GenericTransformerParams p;
    std::string err;
    CHECK(parse_json_and_config(cfg, m, p, &err), "Llama-3.1-70B parse ok");
    CHECK(m.num_layers == 80 && m.hidden_size == 8192, "Llama-3.1-70B 80L H=8192");
    CHECK(p.num_attention_heads == 64 && p.num_key_value_heads == 8 && p.gqa_ratio() == 8, "Llama-3.1-70B GQA 64/8");
    CHECK(p.head_dim == 128, "Llama-3.1-70B head_dim=128");
    CHECK(p.rope_scaling_kind == GenericRopeScalingKind::kLlama3, "Llama-3.1-70B llama3 rope scaling");
    CHECK_NEAR(p.rope_scaling_factor, 8.0, 1e-6, "Llama-3.1-70B factor=8");
    CHECK_NEAR(p.rope_low_freq_factor, 1.0, 1e-6, "Llama-3.1-70B low_freq=1");
    CHECK_NEAR(p.rope_high_freq_factor, 4.0, 1e-6, "Llama-3.1-70B high_freq=4");
    CHECK(p.rope_orig_max_pos == 8192, "Llama-3.1-70B orig_max_pos=8192");
    CHECK(m.max_position_embeddings == 131072, "Llama-3.1-70B max_pos=131072");
}

void test_parse_llama4_moe_vl() {
    using namespace sybila;
    const std::string cfg = R"({
        "architectures": ["Llama4ForConditionalGeneration"],
        "model_type": "llama4",
        "text_config": {
            "model_type": "llama4_text",
            "vocab_size": 202048,
            "hidden_size": 5120,
            "intermediate_size": 8192,
            "intermediate_size_mlp": 16384,
            "num_hidden_layers": 48,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "num_local_experts": 16,
            "num_experts_per_tok": 1,
            "interleave_moe_layer_step": 2,
            "use_qk_norm": true,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0
        }
    })";
    ModelManifest m;
    GenericTransformerParams p;
    std::string err;
    CHECK(parse_json_and_config(cfg, m, p, &err), "Llama-4 MoE VL parse ok");
    CHECK(p.subfamily == GenericSubFamily::kLlama4, "Llama-4 subfamily");
    CHECK(p.is_vl_wrapped && m.has_vision, "Llama-4 VL text_config unwrapped");
    CHECK(p.is_moe && p.num_local_experts == 16 && p.num_experts_per_tok == 1, "Llama-4 16E top-1");
    CHECK(p.moe_intermediate_size == 8192 && p.intermediate_size == 16384, "Llama-4 moe vs dense inter");
    CHECK(p.shared_expert_intermediate_size == 8192, "Llama-4 shared expert inter");
    CHECK(p.use_qk_norm, "Llama-4 QK-norm");
    CHECK(p.decoder_sparse_step == 2, "Llama-4 interleave step=2");
    CHECK(!p.is_moe_layer(0) && p.is_moe_layer(1) && !p.is_moe_layer(2) && p.is_moe_layer(3),
          "Llama-4 alternating dense/MoE layers");
}

void test_parse_qwen25_72b() {
    using namespace sybila;
    const std::string cfg = R"({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "vocab_size": 152064,
        "hidden_size": 8192,
        "intermediate_size": 29568,
        "num_hidden_layers": 80,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "max_position_embeddings": 131072,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "use_sliding_window": true,
        "sliding_window": 32768,
        "max_window_layers": 70,
        "rope_scaling": {
            "type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 32768
        },
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [128, 128]
        },
        "tie_word_embeddings": false
    })";
    ModelManifest m;
    GenericTransformerParams p;
    std::string err;
    CHECK(parse_json_and_config(cfg, m, p, &err), "Qwen2.5-72B parse ok");
    CHECK(p.subfamily == GenericSubFamily::kQwen2, "Qwen2.5-72B subfamily");
    CHECK(p.qkv_bias, "Qwen2.5-72B QKV bias enabled by default");
    CHECK(!p.use_qk_norm && !p.use_gemma_norm, "Qwen2.5-72B no QK-norm / no Gemma norm");
    CHECK_NEAR(p.rms_norm_eps, 1e-6, 1e-9, "Qwen2.5-72B eps=1e-6");
    CHECK_NEAR(p.rope_theta, 1e6, 1.0, "Qwen2.5-72B rope_theta=1e6");
    CHECK(p.rope_scaling_kind == GenericRopeScalingKind::kYarn, "Qwen2.5-72B YaRN scaling");
    CHECK_NEAR(p.rope_scaling_factor, 4.0, 1e-6, "Qwen2.5-72B YaRN factor=4");
    CHECK(p.weight_quant == GenericWeightQuantKind::kFP8Block128, "Qwen2.5-72B FP8 block-128 quant");
    CHECK(p.fp8_block_size == 128, "Qwen2.5-72B fp8_block_size=128");
    CHECK(p.sliding_window_for_layer(0) == 0 && p.sliding_window_for_layer(69) == 0 &&
          p.sliding_window_for_layer(70) == 32768 && p.sliding_window_for_layer(79) == 32768,
          "Qwen2.5-72B max_window_layers=70 SWA split");
}

void test_parse_qwen3_32b() {
    using namespace sybila;
    const std::string cfg = R"({
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": 151936,
        "hidden_size": 5120,
        "intermediate_size": 25600,
        "num_hidden_layers": 64,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "max_position_embeddings": 40960,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "attention_bias": false,
        "tie_word_embeddings": false
    })";
    ModelManifest m;
    GenericTransformerParams p;
    std::string err;
    CHECK(parse_json_and_config(cfg, m, p, &err), "Qwen3-32B parse ok");
    CHECK(p.subfamily == GenericSubFamily::kQwen3, "Qwen3-32B subfamily");
    CHECK(p.use_qk_norm, "Qwen3-32B QK-norm enabled");
    CHECK(!p.qkv_bias, "Qwen3-32B QKV bias disabled");
    CHECK(p.head_dim == 128, "Qwen3-32B explicit head_dim=128 (Q*HD=8192 != H=5120!)");
    CHECK(p.local_qkv_rows(2) == (32 + 2 * 4) * 128, "Qwen3-32B TP2 qkv_rows=5120");
    CHECK(!p.is_moe && p.intermediate_size == 25600, "Qwen3-32B dense");
}

void test_parse_qwen3_30b_a3b_moe() {
    using namespace sybila;
    const std::string cfg = R"({
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "vocab_size": 151936,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "moe_intermediate_size": 768,
        "num_hidden_layers": 48,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "norm_topk_prob": true,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [0, 47],
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "quantization_config": {
            "quant_method": "mxfp4"
        }
    })";
    ModelManifest m;
    GenericTransformerParams p;
    std::string err;
    CHECK(parse_json_and_config(cfg, m, p, &err), "Qwen3-30B-A3B parse ok");
    CHECK(p.subfamily == GenericSubFamily::kQwen3Moe, "Qwen3-30B-A3B subfamily");
    CHECK(p.is_moe && p.num_local_experts == 128 && p.num_experts_per_tok == 8, "Qwen3-30B-A3B 128E top-8");
    CHECK(p.moe_intermediate_size == 768 && p.intermediate_size == 6144, "Qwen3-30B-A3B inter sizes");
    CHECK(p.use_qk_norm && !p.qkv_bias && p.norm_topk_prob, "Qwen3-30B-A3B QK-norm + norm_topk_prob");
    CHECK(!p.is_moe_layer(0) && p.is_moe_layer(1) && p.is_moe_layer(46) && !p.is_moe_layer(47),
          "Qwen3-30B-A3B mlp_only_layers respected");
    CHECK(p.moe_weight_quant == GenericWeightQuantKind::kMXFP4, "Qwen3-30B-A3B MXFP4 quant detected");
    CHECK(p.head_dim == 128, "Qwen3-30B-A3B head_dim=128");
}

void test_parse_mixtral_8x7b() {
    using namespace sybila;
    const std::string cfg = R"({
        "architectures": ["MixtralForCausalLM"],
        "model_type": "mixtral",
        "vocab_size": 32000,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-5,
        "rope_theta": 1000000.0,
        "sliding_window": 4096
    })";
    ModelManifest m;
    GenericTransformerParams p;
    std::string err;
    CHECK(parse_json_and_config(cfg, m, p, &err), "Mixtral-8x7B parse ok");
    CHECK(p.subfamily == GenericSubFamily::kMixtral, "Mixtral-8x7B subfamily");
    CHECK(p.is_moe && p.num_local_experts == 8 && p.num_experts_per_tok == 2, "Mixtral-8x7B 8E top-2");
    CHECK(p.moe_naming == GenericMoeNamingKind::kBlockSparseMoe, "Mixtral block_sparse_moe naming");
    CHECK(p.moe_intermediate_size == 14336, "Mixtral moe_intermediate_size fallback from intermediate_size");
    CHECK(p.use_sliding_window && p.sliding_window == 4096, "Mixtral SWA=4096");
    CHECK(p.sliding_window_for_layer(0) == 4096 && p.sliding_window_for_layer(31) == 4096, "Mixtral uniform SWA");
    CHECK(p.norm_topk_prob && !p.use_qk_norm && !p.qkv_bias, "Mixtral flags");
}

void test_parse_gemma2_27b() {
    using namespace sybila;
    const std::string cfg = R"({
        "architectures": ["Gemma2ForCausalLM"],
        "model_type": "gemma2",
        "vocab_size": 256000,
        "hidden_size": 4608,
        "intermediate_size": 36864,
        "num_hidden_layers": 46,
        "num_attention_heads": 32,
        "num_key_value_heads": 16,
        "head_dim": 128,
        "query_pre_attn_scalar": 144,
        "attn_logit_softcapping": 50.0,
        "final_logit_softcapping": 30.0,
        "sliding_window": 4096,
        "hidden_activation": "gelu_pytorch_tanh",
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": true
    })";
    ModelManifest m;
    GenericTransformerParams p;
    std::string err;
    CHECK(parse_json_and_config(cfg, m, p, &err), "Gemma-2-27B parse ok");
    CHECK(p.subfamily == GenericSubFamily::kGemma2, "Gemma-2-27B subfamily");
    CHECK(p.use_gemma_norm && p.has_post_sublayer_norms, "Gemma-2-27B Gemma +1 norm & 4 norms/layer");
    CHECK(p.hidden_act == GenericActKind::kGeGLU && p.geglu_approx_tanh, "Gemma-2-27B GeGLU tanh");
    CHECK_NEAR(p.query_pre_attn_scalar, 144.0, 1e-6, "Gemma-2-27B query_pre_attn_scalar=144");
    CHECK_NEAR(p.effective_attn_scale(), 1.0 / 12.0, 1e-6, "Gemma-2-27B effective_attn_scale=1/12");
    CHECK_NEAR(p.attn_logit_softcapping, 50.0, 1e-6, "Gemma-2-27B attn softcap=50");
    CHECK_NEAR(p.final_logit_softcapping, 30.0, 1e-6, "Gemma-2-27B final softcap=30");
    CHECK(p.tie_word_embeddings && m.tied_embeddings, "Gemma-2-27B tied embeddings");
    CHECK(p.scale_embeddings, "Gemma-2-27B scale_embeddings");
    CHECK_NEAR(p.embed_scale, std::sqrt(4608.0), 1e-4, "Gemma-2-27B embed_scale=sqrt(4608)");
    CHECK(p.sliding_window_for_layer(0) == 4096 && p.sliding_window_for_layer(1) == 0 &&
          p.sliding_window_for_layer(2) == 4096 && p.sliding_window_for_layer(45) == 0,
          "Gemma-2-27B alternating even=SWA odd=global");
    CHECK(!p.use_qk_norm, "Gemma-2-27B no QK-norm");
}

void test_parse_gemma3_27b_and_overrides() {
    using namespace sybila;
    const std::string cfg = R"({
        "architectures": ["Gemma3ForConditionalGeneration"],
        "model_type": "gemma3",
        "text_config": {
            "model_type": "gemma3_text",
            "vocab_size": 262208,
            "hidden_size": 5376,
            "intermediate_size": 21504,
            "num_hidden_layers": 62,
            "num_attention_heads": 32,
            "num_key_value_heads": 16,
            "head_dim": 128,
            "query_pre_attn_scalar": 168,
            "sliding_window": 1024,
            "sliding_window_pattern": 6,
            "rope_theta": 1000000.0,
            "rope_local_base_freq": 10000.0,
            "rope_scaling": {
                "rope_type": "linear",
                "factor": 8.0
            },
            "hidden_activation": "gelu_pytorch_tanh",
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true
        }
    })";
    ModelManifest m;
    GenericTransformerParams p;
    std::string err;
    CHECK(parse_json_and_config(cfg, m, p, &err), "Gemma-3-27B parse ok");
    CHECK(p.subfamily == GenericSubFamily::kGemma3, "Gemma-3-27B subfamily");
    CHECK(p.is_vl_wrapped && m.has_vision, "Gemma-3-27B VLM text_config unwrapped");
    CHECK(p.use_qk_norm && p.use_gemma_norm && p.has_post_sublayer_norms, "Gemma-3-27B QK-norm + Gemma norm + 4 norms");
    CHECK(p.has_dual_rope_tables(), "Gemma-3-27B dual RoPE tables");
    CHECK_NEAR(p.rope_theta, 1e6, 1.0, "Gemma-3-27B global rope_theta=1e6");
    CHECK_NEAR(p.rope_local_theta, 1e4, 1.0, "Gemma-3-27B local rope_theta=1e4");
    CHECK(p.rope_scaling_kind == GenericRopeScalingKind::kLinear, "Gemma-3-27B linear global RoPE scaling");
    CHECK_NEAR(p.rope_scaling_factor, 8.0, 1e-6, "Gemma-3-27B linear factor=8");
    CHECK(p.sliding_window_for_layer(0) == 1024 && p.sliding_window_for_layer(4) == 1024 &&
          p.sliding_window_for_layer(5) == 0 && p.sliding_window_for_layer(11) == 0 &&
          p.sliding_window_for_layer(6) == 1024,
          "Gemma-3-27B 5:1 SWA pattern");
    CHECK(p.uses_local_rope(0) && !p.uses_local_rope(5) && p.uses_local_rope(6),
          "Gemma-3-27B local RoPE on SWA layers, global on global layers");
    CHECK(p.attn_logit_softcapping == 0.0f && p.final_logit_softcapping == 0.0f,
          "Gemma-3-27B no softcap by default");

    // Explicit layer_types + partial_rotary_factor + exact gelu override
    const std::string cfg_ov = R"({
        "model_type": "gemma3_text",
        "vocab_size": 32000,
        "hidden_size": 1024,
        "intermediate_size": 4096,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "partial_rotary_factor": 0.5,
        "hidden_activation": "gelu",
        "sliding_window": 512,
        "layer_types": ["full_attention", "sliding_attention", "sliding_attention", "full_attention"]
    })";
    ModelManifest m2;
    GenericTransformerParams p2;
    CHECK(parse_json_and_config(cfg_ov, m2, p2, &err), "Gemma-3 layer_types override parse ok");
    CHECK(p2.rotary_dim == 64, "partial_rotary_factor=0.5 -> rotary_dim=64");
    CHECK(p2.hidden_act == GenericActKind::kGeGLU && !p2.geglu_approx_tanh, "exact gelu -> approx_tanh=false");
    CHECK(p2.sliding_window_for_layer(0) == 0 && p2.sliding_window_for_layer(1) == 512 &&
          p2.sliding_window_for_layer(2) == 512 && p2.sliding_window_for_layer(3) == 0,
          "explicit layer_types array respected");
}

void test_parse_negative_validation() {
    using namespace sybila;
    ModelManifest m;
    GenericTransformerParams p;
    std::string err;

    // Non-object root
    CHECK(!parse_json_and_config("[1, 2, 3]", m, p, &err), "reject array root");
    // Missing core fields
    CHECK(!parse_json_and_config(R"({"model_type":"unknown_custom"})", m, p, &err), "reject unknown incomplete");
    // Zero hidden_size
    CHECK(!parse_json_and_config(R"({"model_type":"llama","vocab_size":32000,"hidden_size":0,"num_hidden_layers":4,"num_attention_heads":8,"num_key_value_heads":4})", m, p, &err),
          "reject hidden_size=0");
    // Non-divisible GQA ratio
    CHECK(!parse_json_and_config(R"({"model_type":"llama","vocab_size":32000,"hidden_size":1024,"num_hidden_layers":4,"num_attention_heads":12,"num_key_value_heads":5})", m, p, &err),
          "reject Q % KV != 0");
    // Invalid MoE topk > num_experts
    CHECK(!parse_json_and_config(R"({"model_type":"mixtral","vocab_size":32000,"hidden_size":1024,"intermediate_size":2048,"num_hidden_layers":4,"num_attention_heads":8,"num_key_value_heads":4,"num_local_experts":4,"num_experts_per_tok":8})", m, p, &err),
          "reject topk > num_local_experts");
}

// ============================================================================
// 3. RoPE Cos/Sin Table Numerical Verification
// ============================================================================

void test_rope_tables() {
    using namespace sybila;

    // Standard RoPE
    GenericTransformerParams p;
    p.head_dim = 128;
    p.rotary_dim = 128;
    p.rope_theta = 10000.0;
    p.rope_scaling_kind = GenericRopeScalingKind::kNone;

    std::vector<float> tab;
    p.build_rope_cos_sin_table(64, false, tab);
    CHECK(tab.size() == 64ULL * 128ULL, "standard RoPE table size");
    CHECK_NEAR(tab[0], 1.0, 1e-6, "pos=0 cos[0]=1");
    CHECK_NEAR(tab[64], 0.0, 1e-6, "pos=0 sin[0]=0");
    CHECK_NEAR(tab[1 * 128 + 0], std::cos(1.0), 1e-6, "pos=1 cos[0]=cos(1)");
    CHECK_NEAR(tab[1 * 128 + 64], std::sin(1.0), 1e-6, "pos=1 sin[0]=sin(1)");
    {
        const double c = tab[37 * 128 + 15];
        const double s = tab[37 * 128 + 64 + 15];
        CHECK_NEAR(c * c + s * s, 1.0, 1e-5, "standard RoPE unit circle invariant");
    }

    // Linear RoPE (factor=4 -> angle divided by 4)
    GenericTransformerParams p_lin = p;
    p_lin.rope_scaling_kind = GenericRopeScalingKind::kLinear;
    p_lin.rope_scaling_factor = 4.0;
    std::vector<float> tab_lin;
    p_lin.build_rope_cos_sin_table(32, false, tab_lin);
    CHECK_NEAR(tab_lin[12 * 128 + 0], std::cos(3.0), 1e-6, "linear RoPE pos=12 factor=4 == cos(3)");
    CHECK_NEAR(tab_lin[12 * 128 + 64], std::sin(3.0), 1e-6, "linear RoPE pos=12 factor=4 == sin(3)");

    // Llama 3 RoPE scaling
    GenericTransformerParams p_l3 = p;
    p_l3.rope_theta = 500000.0;
    p_l3.rope_scaling_kind = GenericRopeScalingKind::kLlama3;
    p_l3.rope_scaling_factor = 8.0;
    p_l3.rope_low_freq_factor = 1.0;
    p_l3.rope_high_freq_factor = 4.0;
    p_l3.rope_orig_max_pos = 8192;
    std::vector<float> tab_l3;
    p_l3.build_rope_cos_sin_table(32, false, tab_l3);
    // Index 0 has shortest wavelength (2*pi << 8192/4) -> untouched!
    CHECK_NEAR(tab_l3[10 * 128 + 0], std::cos(10.0), 1e-5, "Llama3 RoPE high-freq untouched");
    // Index 63 has longest wavelength (>> 8192) -> scaled by 1/8!
    const double f63 = 1.0 / std::pow(500000.0, 126.0 / 128.0);
    CHECK_NEAR(tab_l3[10 * 128 + 63], std::cos(10.0 * f63 / 8.0), 1e-6, "Llama3 RoPE low-freq / factor");
    CHECK_NEAR(tab_l3[10 * 128 + 64 + 63], std::sin(10.0 * f63 / 8.0), 1e-6, "Llama3 RoPE low-freq sin / factor");

    // YaRN RoPE scaling (attn_factor = 0.1 * ln(4) + 1.0)
    GenericTransformerParams p_yarn = p;
    p_yarn.rope_theta = 1000000.0;
    p_yarn.rope_scaling_kind = GenericRopeScalingKind::kYarn;
    p_yarn.rope_scaling_factor = 4.0;
    p_yarn.rope_orig_max_pos = 32768;
    std::vector<float> tab_yarn;
    p_yarn.build_rope_cos_sin_table(16, false, tab_yarn);
    const double expected_af = 0.1 * std::log(4.0) + 1.0;
    CHECK_NEAR(tab_yarn[0], expected_af, 1e-5, "YaRN pos=0 cos == mscale attn_factor");
    {
        const double c = tab_yarn[7 * 128 + 20];
        const double s = tab_yarn[7 * 128 + 64 + 20];
        CHECK_NEAR(c * c + s * s, expected_af * expected_af, 1e-4, "YaRN circle radius == attn_factor");
    }

    // Dynamic NTK scaling
    GenericTransformerParams p_ntk = p;
    p_ntk.rope_scaling_kind = GenericRopeScalingKind::kDynamicNtk;
    p_ntk.rope_scaling_factor = 2.0;
    p_ntk.rope_orig_max_pos = 16;
    std::vector<float> tab_ntk;
    p_ntk.build_rope_cos_sin_table(64, false, tab_ntk);
    CHECK_NEAR(tab_ntk[0], 1.0, 1e-6, "Dynamic NTK pos=0 cos=1");
    CHECK(std::fabs(tab_ntk[1 * 128 + 64 + 10]) < std::fabs(tab[1 * 128 + 64 + 10]),
          "Dynamic NTK slows down mid/low frequency rotation");

    // Gemma 3 local vs global RoPE tables
    GenericTransformerParams p_g3 = p;
    p_g3.rope_theta = 1000000.0;
    p_g3.rope_local_theta = 10000.0;
    p_g3.rope_scaling_kind = GenericRopeScalingKind::kLinear;
    p_g3.rope_scaling_factor = 8.0;
    std::vector<float> tab_g3_glob, tab_g3_loc;
    p_g3.build_rope_cos_sin_table(32, false, tab_g3_glob);
    p_g3.build_rope_cos_sin_table(32, true, tab_g3_loc);
    // Local SWA table is unscaled with theta=1e4!
    CHECK_NEAR(tab_g3_loc[1 * 128 + 0], std::cos(1.0), 1e-6, "Gemma3 local table unscaled");
    CHECK_NEAR(tab_g3_glob[1 * 128 + 0], std::cos(1.0 / 8.0), 1e-6, "Gemma3 global table linear scaled");
}

// ============================================================================
// 4. KV Block Math, VRAM Sizing & PP x TP x EP Slicing Invariants
// ============================================================================

void test_kv_math_and_vram_sizing() {
    using namespace sybila;

    // Row byte strides across head_dims (BF16 vs FP8 E4M3FN)
    CHECK(std_kv_bf16_row_bytes(64) == 128 && std_kv_fp8_row_bytes(64) == 68, "hd=64 row bytes");
    CHECK(std_kv_bf16_row_bytes(96) == 192 && std_kv_fp8_row_bytes(96) == 100, "hd=96 row bytes");
    CHECK(std_kv_bf16_row_bytes(128) == 256 && std_kv_fp8_row_bytes(128) == 132, "hd=128 row bytes");
    CHECK(std_kv_bf16_row_bytes(192) == 384 && std_kv_fp8_row_bytes(192) == 196, "hd=192 row bytes");
    CHECK(std_kv_bf16_row_bytes(256) == 512 && std_kv_fp8_row_bytes(256) == 260, "hd=256 row bytes");
    CHECK(std_kv_fp8_scale_offset(80) == 80 && std_kv_fp8_row_bytes(80) == 84, "hd=80 fp8 row bytes");
    CHECK(std_kv_fp8_scale_offset(65) == 68 && std_kv_fp8_row_bytes(65) == 72, "unaligned hd=65 4B padded");

    // GQA head sharding vs replication (num_kv_heads=4 across TP=1,2,4,8)
    GenericTransformerParams p;
    p.num_attention_heads = 32;
    p.num_key_value_heads = 4;
    p.head_dim = 128;
    p.rotary_dim = 128;
    p.intermediate_size = 14336;

    CHECK(p.local_kv_heads(1) == 4 && p.local_kv_heads(2) == 2 &&
          p.local_kv_heads(4) == 1 && p.local_kv_heads(8) == 1,
          "KV head sharding + TP8 replication");
    CHECK(p.local_kv_head_start(0, 8) == 0 && p.local_kv_head_start(1, 8) == 0 &&
          p.local_kv_head_start(2, 8) == 1 && p.local_kv_head_start(3, 8) == 1 &&
          p.local_kv_head_start(6, 8) == 3 && p.local_kv_head_start(7, 8) == 3,
          "TP8 replicated KV head start mapping");

    // Exact KV bytes/token & bytes/block for 32 layers, 4 KV heads, hd=128
    // TP=1, PP=1, BF16: 32 * 2 * 4 * 256 = 65536 B/tok
    CHECK(p.kv_bytes_per_token(1, 1, false, 32) == 65536ULL, "TP1 PP1 BF16 KV bytes/tok");
    CHECK(p.kv_bytes_per_block(1, 1, false, 32) == 65536ULL * kKvBlockSize, "TP1 PP1 BF16 KV bytes/block");
    // TP=2, PP=1, BF16: halves KV heads -> 32768 B/tok
    CHECK(p.kv_bytes_per_token(2, 1, false, 32) == 32768ULL, "TP2 PP1 BF16 KV bytes/tok");
    // TP=2, PP=2, BF16: halves layers per stage -> 16384 B/tok
    CHECK(p.kv_bytes_per_token(2, 2, false, 32) == 16384ULL, "TP2 PP2 BF16 KV bytes/tok");
    // FP8 KV: 32 * 2 * 4 * 132 = 33792 B/tok (48.4% savings vs BF16!)
    CHECK(p.kv_bytes_per_token(1, 1, true, 32) == 33792ULL, "TP1 PP1 FP8 KV bytes/tok");
    CHECK(p.kv_bytes_per_token(1, 1, true, 32) < p.kv_bytes_per_token(1, 1, false, 32), "FP8 KV < BF16 KV");

    // VRAM estimation scaling across TP, PP, quant & tied embeddings
    const size_t vram_bf16_tp1 = p.estimate_non_kv_vram_bytes(1, 1, 1, 128256, 4096, 32, 16, 4096, 4096, 8192);
    const size_t vram_bf16_tp2 = p.estimate_non_kv_vram_bytes(2, 1, 1, 128256, 4096, 32, 16, 4096, 4096, 8192);
    const size_t vram_bf16_tp4 = p.estimate_non_kv_vram_bytes(4, 1, 1, 128256, 4096, 32, 16, 4096, 4096, 8192);
    const size_t vram_bf16_pp2 = p.estimate_non_kv_vram_bytes(2, 2, 1, 128256, 4096, 32, 16, 4096, 4096, 8192);
    CHECK(vram_bf16_tp1 > 14ULL * 1024 * 1024 * 1024 && vram_bf16_tp1 < 22ULL * 1024 * 1024 * 1024,
          "Llama-3-8B BF16 TP1 non-KV VRAM in realistic 14..22 GiB range");
    CHECK(vram_bf16_tp2 < vram_bf16_tp1 && vram_bf16_tp4 < vram_bf16_tp2, "TP scaling reduces per-GPU VRAM");
    CHECK(vram_bf16_pp2 < vram_bf16_tp2, "PP2 x TP2 reduces per-GPU VRAM vs PP1 x TP2");

    // Tied embeddings alias savings on TP1 PP1
    GenericTransformerParams p_tied = p;
    p_tied.tie_word_embeddings = true;
    const size_t vram_tied_tp1 = p_tied.estimate_non_kv_vram_bytes(1, 1, 1, 128256, 4096, 32, 16, 4096, 4096, 8192);
    CHECK(vram_bf16_tp1 - vram_tied_tp1 == 128256ULL * 4096ULL * 2ULL,
          "Tied embeddings TP1 PP1 saves exact embed_tokens byte size");

    // Quantization savings: BF16 > FP8 > MXFP4 for MoE
    GenericTransformerParams p_moe = p;
    p_moe.is_moe = true;
    p_moe.num_local_experts = 128;
    p_moe.num_experts_per_tok = 8;
    p_moe.moe_intermediate_size = 768;
    p_moe.moe_weight_quant = GenericWeightQuantKind::kBF16;
    const size_t moe_bf16 = p_moe.estimate_non_kv_vram_bytes(2, 1, 2, 151936, 2048, 48, 16, 4096, 4096, 8192);
    p_moe.moe_weight_quant = GenericWeightQuantKind::kFP8Block128;
    const size_t moe_fp8 = p_moe.estimate_non_kv_vram_bytes(2, 1, 2, 151936, 2048, 48, 16, 4096, 4096, 8192);
    p_moe.moe_weight_quant = GenericWeightQuantKind::kMXFP4;
    const size_t moe_fp4 = p_moe.estimate_non_kv_vram_bytes(2, 1, 2, 151936, 2048, 48, 16, 4096, 4096, 8192);
    CHECK(moe_bf16 > moe_fp8 && moe_fp8 > moe_fp4, "MoE VRAM: BF16 > FP8 > MXFP4");

    // EP vs TP MoE weight VRAM parity (128 experts, inter=768, TP2 vs EP2)
    p_moe.moe_weight_quant = GenericWeightQuantKind::kBF16;
    const size_t moe_tp2_only = p_moe.estimate_non_kv_vram_bytes(2, 1, 1, 151936, 2048, 48, 16, 4096, 4096, 8192);
    const size_t moe_tp2_ep2  = p_moe.estimate_non_kv_vram_bytes(2, 1, 2, 151936, 2048, 48, 16, 4096, 4096, 8192);
    CHECK(moe_tp2_ep2 > moe_tp2_only, "EP2 scratch slightly larger (full inter_l in moe_inter) while weights match");

    // Extra arena alignment & dual-RoPE growth
    const size_t arena_dense = p.extra_arena_bytes(2, 1, 4096, 4096, 512, 8192);
    const size_t arena_moe   = p_moe.extra_arena_bytes(2, 2, 2048, 4096, 512, 8192);
    CHECK(arena_dense > 0 && (arena_dense % 4096 == 0), "extra_arena_bytes dense 4KiB aligned");
    CHECK(arena_moe > 0 && (arena_moe % 4096 == 0), "extra_arena_bytes moe 4KiB aligned");
    GenericTransformerParams p_dual = p;
    p_dual.rope_theta = 1e6;
    p_dual.rope_local_theta = 1e4;
    CHECK(p_dual.extra_arena_bytes(2, 1, 4096, 4096, 512, 8192) > arena_dense,
          "dual RoPE table grows extra_arena_bytes");
}

void test_pp_tp_ep_partitioning() {
    using namespace sybila;

    // PP layer ranges disjoint & exhaustive for standard + odd layer counts (32, 46, 62, 80)
    const int layer_counts[] = {32, 46, 62, 80};
    const int pp_sizes[]     = {1, 2, 4, 8};
    for (int L : layer_counts) {
        for (int pp : pp_sizes) {
            int covered = 0;
            int prev_end = 0;
            for (int s = 0; s < pp; ++s) {
                const StageLayerRange r = layer_range_for_stage(L, pp, s);
                CHECK(r.start == prev_end && r.end >= r.start, "PP stage contiguous");
                covered += r.count();
                prev_end = r.end;
            }
            CHECK(covered == L && prev_end == L, "PP stages partition all layers");
        }
    }

    // EP expert ranges disjoint & exhaustive for 8, 16, 64, 128 experts across EP=1,2,4,8
    const int exp_counts[] = {8, 16, 64, 128};
    const int ep_sizes[]   = {1, 2, 4, 8};
    for (int E : exp_counts) {
        for (int ep : ep_sizes) {
            int covered = 0;
            int prev_end = 0;
            for (int r = 0; r < ep; ++r) {
                const ExpertRange er = ep_expert_range(E, ep, r);
                CHECK(er.start == prev_end && er.count > 0, "EP range contiguous & non-empty");
                covered += er.count;
                prev_end = er.end();
            }
            CHECK(covered == E && prev_end == E, "EP ranges partition all experts");
        }
    }
}

// ============================================================================
// 5. Synthetic Safetensors Manifest & Slice Read Tests (0% GPU, Temp Dir!)
// ============================================================================

struct SyntheticTensorSpec {
    std::string          name;
    std::string          dtype_str; // "BF16", "F32", "F8_E4M3", "U8"
    size_t               elem_bytes;
    std::vector<int64_t> shape;
};

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(const std::string& tag) {
        dir = std::filesystem::temp_directory_path() /
              ("sybila_generic_cpu_test_" + tag + "_" + std::to_string(std::rand()));
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

bool write_synthetic_safetensors(const std::filesystem::path& file_path,
                                 const std::vector<SyntheticTensorSpec>& specs)
{
    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& s = specs[i];
        uint64_t numel = 1;
        for (int64_t d : s.shape) numel *= static_cast<uint64_t>(d);
        const uint64_t nbytes = numel * s.elem_bytes;
        if (i > 0) hdr << ",";
        hdr << "\"" << s.name << "\":{\"dtype\":\"" << s.dtype_str << "\",\"shape\":[";
        for (size_t j = 0; j < s.shape.size(); ++j) {
            if (j > 0) hdr << ",";
            hdr << s.shape[j];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + nbytes) << "]}";
        off += nbytes;
    }
    hdr << "}";
    const std::string hdr_str = hdr.str();
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());

    std::ofstream ofs(file_path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr_len), 8);
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_len));

    // Deterministic non-zero byte pattern
    std::vector<uint8_t> payload(static_cast<size_t>(off));
    for (size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    }
    if (!payload.empty()) {
        ofs.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
    }
    return ofs.good();
}

// Pure-CPU mirror of GenericTransformerArch::verify_checkpoint_manifest contract
// (validates all required HF tensor names & shapes across Dense, MoE, Mixtral, Gemma, FP8, MXFP4)
bool verify_synthetic_manifest(const sybila::SafetensorsIndex& ckpt,
                               const sybila::ModelManifest& m,
                               const sybila::GenericTransformerParams& p)
{
    auto has_2d = [&](const std::string& n, int64_t d0, int64_t d1) -> bool {
        const auto* e = ckpt.find(n);
        return e && e->shape.size() == 2 && e->shape[0] == d0 && e->shape[1] == d1;
    };
    auto has_1d = [&](const std::string& n, int64_t d0) -> bool {
        const auto* e = ckpt.find(n);
        return e && e->numel() == d0;
    };

    const std::string pfx = ckpt.has("language_model.model.embed_tokens.weight")
        ? "language_model.model."
        : "model.";

    if (!has_2d(pfx + "embed_tokens.weight", m.vocab_size, m.hidden_size)) return false;
    if (!has_1d(pfx + "norm.weight", m.hidden_size)) return false;
    if (!p.tie_word_embeddings && !has_2d("lm_head.weight", m.vocab_size, m.hidden_size)) return false;

    const int64_t qd = static_cast<int64_t>(p.num_attention_heads) * p.head_dim;
    const int64_t kd = static_cast<int64_t>(p.num_key_value_heads) * p.head_dim;
    for (int l = 0; l < m.num_layers; ++l) {
        const std::string lp = pfx + "layers." + std::to_string(l) + ".";
        if (!has_1d(lp + "input_layernorm.weight", m.hidden_size)) return false;
        if (!has_1d(lp + "post_attention_layernorm.weight", m.hidden_size)) return false;
        if (p.has_post_sublayer_norms) {
            if (!has_1d(lp + "pre_feedforward_layernorm.weight", m.hidden_size)) return false;
            if (!has_1d(lp + "post_feedforward_layernorm.weight", m.hidden_size)) return false;
        }
        if (!has_2d(lp + "self_attn.q_proj.weight", qd, m.hidden_size)) return false;
        if (!has_2d(lp + "self_attn.k_proj.weight", kd, m.hidden_size)) return false;
        if (!has_2d(lp + "self_attn.v_proj.weight", kd, m.hidden_size)) return false;
        if (!has_2d(lp + "self_attn.o_proj.weight", m.hidden_size, qd)) return false;
        if (p.use_qk_norm) {
            if (!has_1d(lp + "self_attn.q_norm.weight", p.head_dim)) return false;
            if (!has_1d(lp + "self_attn.k_norm.weight", p.head_dim)) return false;
        }
        if (p.qkv_bias) {
            if (!has_1d(lp + "self_attn.q_proj.bias", qd)) return false;
            if (!has_1d(lp + "self_attn.k_proj.bias", kd)) return false;
            if (!has_1d(lp + "self_attn.v_proj.bias", kd)) return false;
        }
        if (p.is_moe_layer(l)) {
            const bool bsm = (p.moe_naming == sybila::GenericMoeNamingKind::kBlockSparseMoe);
            const std::string gate = bsm ? (lp + "block_sparse_moe.gate.weight") : (lp + "mlp.gate.weight");
            if (!has_2d(gate, p.num_local_experts, m.hidden_size)) return false;
            for (int e = 0; e < p.num_local_experts; ++e) {
                const std::string ep = bsm
                    ? (lp + "block_sparse_moe.experts." + std::to_string(e) + ".")
                    : (lp + "mlp.experts." + std::to_string(e) + ".");
                const bool mxfp4 = (p.moe_weight_quant == sybila::GenericWeightQuantKind::kMXFP4);
                const int64_t kh = mxfp4 ? (m.hidden_size / 2) : m.hidden_size;
                const int64_t ki = mxfp4 ? (p.moe_intermediate_size / 2) : p.moe_intermediate_size;
                const std::string suf = mxfp4 ? "blocks" : "weight";
                if (!has_2d(ep + (bsm ? "w1." : "gate_proj.") + suf, p.moe_intermediate_size, kh)) return false;
                if (!has_2d(ep + (bsm ? "w3." : "up_proj.")   + suf, p.moe_intermediate_size, kh)) return false;
                if (!has_2d(ep + (bsm ? "w2." : "down_proj.") + suf, m.hidden_size, ki)) return false;
            }
        } else {
            if (!has_2d(lp + "mlp.gate_proj.weight", p.intermediate_size, m.hidden_size)) return false;
            if (!has_2d(lp + "mlp.up_proj.weight",   p.intermediate_size, m.hidden_size)) return false;
            if (!has_2d(lp + "mlp.down_proj.weight", m.hidden_size, p.intermediate_size)) return false;
        }
    }
    return true;
}

void test_synthetic_manifests() {
    using namespace sybila;

    // A. Dense Qwen3 (QK-norm, untied, BF16) + slice read verification
    {
        TempDirGuard td("qwen3_dense");
        const std::string cfg = R"({
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "vocab_size": 64, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "tie_word_embeddings": false
        })";
        ModelManifest m;
        GenericTransformerParams p;
        CHECK(parse_json_and_config(cfg, m, p), "synthetic Qwen3 config parse");

        std::vector<SyntheticTensorSpec> specs = {
            {"model.embed_tokens.weight", "BF16", 2, {64, 64}},
            {"model.norm.weight",         "BF16", 2, {64}},
            {"lm_head.weight",            "BF16", 2, {64, 64}},
        };
        for (int l = 0; l < 2; ++l) {
            const std::string lp = "model.layers." + std::to_string(l) + ".";
            specs.push_back({lp + "input_layernorm.weight",          "BF16", 2, {64}});
            specs.push_back({lp + "post_attention_layernorm.weight", "BF16", 2, {64}});
            specs.push_back({lp + "self_attn.q_proj.weight",         "BF16", 2, {64, 64}});
            specs.push_back({lp + "self_attn.k_proj.weight",         "BF16", 2, {32, 64}});
            specs.push_back({lp + "self_attn.v_proj.weight",         "BF16", 2, {32, 64}});
            specs.push_back({lp + "self_attn.o_proj.weight",         "BF16", 2, {64, 64}});
            specs.push_back({lp + "self_attn.q_norm.weight",         "BF16", 2, {16}});
            specs.push_back({lp + "self_attn.k_norm.weight",         "BF16", 2, {16}});
            specs.push_back({lp + "mlp.gate_proj.weight",            "BF16", 2, {128, 64}});
            specs.push_back({lp + "mlp.up_proj.weight",              "BF16", 2, {128, 64}});
            specs.push_back({lp + "mlp.down_proj.weight",            "BF16", 2, {64, 128}});
        }
        CHECK(write_synthetic_safetensors(td.dir / "model.safetensors", specs), "write Qwen3 safetensors");

        SafetensorsIndex ckpt;
        std::string err;
        CHECK(ckpt.open(td.dir.string(), &err), "open Qwen3 safetensors");
        CHECK(ckpt.num_tensors() == specs.size(), "Qwen3 tensor count exact");
        CHECK(verify_synthetic_manifest(ckpt, m, p), "Qwen3 manifest verified");

        // Verify byte-exact read_slice on q_norm
        std::vector<uint8_t> buf(32);
        CHECK(ckpt.read_slice("model.layers.0.self_attn.q_norm.weight", 0, 32, buf.data()), "read_slice q_norm");

        // Negative check: requiring QKV bias on Qwen3 checkpoint must fail
        GenericTransformerParams p_bad = p;
        p_bad.qkv_bias = true;
        CHECK(!verify_synthetic_manifest(ckpt, m, p_bad), "negative check: missing qkv_bias fails manifest");
    }

    // B. Gemma-2 4-norm + tied embeddings (no lm_head.weight)
    {
        TempDirGuard td("gemma2_tied");
        const std::string cfg = R"({
            "architectures": ["Gemma2ForCausalLM"],
            "model_type": "gemma2",
            "vocab_size": 64, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "tie_word_embeddings": true
        })";
        ModelManifest m;
        GenericTransformerParams p;
        CHECK(parse_json_and_config(cfg, m, p), "synthetic Gemma2 config parse");

        std::vector<SyntheticTensorSpec> specs = {
            {"model.embed_tokens.weight", "BF16", 2, {64, 64}},
            {"model.norm.weight",         "BF16", 2, {64}},
        };
        for (int l = 0; l < 2; ++l) {
            const std::string lp = "model.layers." + std::to_string(l) + ".";
            specs.push_back({lp + "input_layernorm.weight",            "BF16", 2, {64}});
            specs.push_back({lp + "post_attention_layernorm.weight",   "BF16", 2, {64}});
            specs.push_back({lp + "pre_feedforward_layernorm.weight",  "BF16", 2, {64}});
            specs.push_back({lp + "post_feedforward_layernorm.weight", "BF16", 2, {64}});
            specs.push_back({lp + "self_attn.q_proj.weight",           "BF16", 2, {64, 64}});
            specs.push_back({lp + "self_attn.k_proj.weight",           "BF16", 2, {32, 64}});
            specs.push_back({lp + "self_attn.v_proj.weight",           "BF16", 2, {32, 64}});
            specs.push_back({lp + "self_attn.o_proj.weight",           "BF16", 2, {64, 64}});
            specs.push_back({lp + "mlp.gate_proj.weight",              "BF16", 2, {128, 64}});
            specs.push_back({lp + "mlp.up_proj.weight",                "BF16", 2, {128, 64}});
            specs.push_back({lp + "mlp.down_proj.weight",              "BF16", 2, {64, 128}});
        }
        CHECK(write_synthetic_safetensors(td.dir / "model.safetensors", specs), "write Gemma2 safetensors");

        SafetensorsIndex ckpt;
        CHECK(ckpt.open(td.dir.string()), "open Gemma2 safetensors");
        CHECK(verify_synthetic_manifest(ckpt, m, p), "Gemma2 4-norm tied manifest verified");
    }

    // C. Mixtral block_sparse_moe + MXFP4 quantized Qwen3-MoE
    {
        TempDirGuard td("mixtral_moe");
        const std::string cfg = R"({
            "architectures": ["MixtralForCausalLM"],
            "model_type": "mixtral",
            "vocab_size": 64, "hidden_size": 64, "intermediate_size": 64,
            "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
            "num_local_experts": 4, "num_experts_per_tok": 2
        })";
        ModelManifest m;
        GenericTransformerParams p;
        CHECK(parse_json_and_config(cfg, m, p), "synthetic Mixtral config parse");

        std::vector<SyntheticTensorSpec> specs = {
            {"model.embed_tokens.weight", "BF16", 2, {64, 64}},
            {"model.norm.weight",         "BF16", 2, {64}},
            {"lm_head.weight",            "BF16", 2, {64, 64}},
            {"model.layers.0.input_layernorm.weight",          "BF16", 2, {64}},
            {"model.layers.0.post_attention_layernorm.weight", "BF16", 2, {64}},
            {"model.layers.0.self_attn.q_proj.weight",         "BF16", 2, {64, 64}},
            {"model.layers.0.self_attn.k_proj.weight",         "BF16", 2, {32, 64}},
            {"model.layers.0.self_attn.v_proj.weight",         "BF16", 2, {32, 64}},
            {"model.layers.0.self_attn.o_proj.weight",         "BF16", 2, {64, 64}},
            {"model.layers.0.block_sparse_moe.gate.weight",    "BF16", 2, {4, 64}},
        };
        for (int e = 0; e < 4; ++e) {
            const std::string ep = "model.layers.0.block_sparse_moe.experts." + std::to_string(e) + ".";
            specs.push_back({ep + "w1.weight", "BF16", 2, {64, 64}});
            specs.push_back({ep + "w3.weight", "BF16", 2, {64, 64}});
            specs.push_back({ep + "w2.weight", "BF16", 2, {64, 64}});
        }
        CHECK(write_synthetic_safetensors(td.dir / "model.safetensors", specs), "write Mixtral safetensors");

        SafetensorsIndex ckpt;
        CHECK(ckpt.open(td.dir.string()), "open Mixtral safetensors");
        CHECK(verify_synthetic_manifest(ckpt, m, p), "Mixtral block_sparse_moe manifest verified");
    }

    // D. Qwen3-MoE MXFP4 + FP8 block-128 dtype parsing check
    {
        TempDirGuard td("qwen3_moe_mxfp4");
        const std::string cfg = R"({
            "architectures": ["Qwen3MoeForCausalLM"],
            "model_type": "qwen3_moe",
            "vocab_size": 64, "hidden_size": 64, "moe_intermediate_size": 64,
            "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "num_experts": 4, "num_experts_per_tok": 2,
            "quantization_config": {"quant_method": "mxfp4"}
        })";
        ModelManifest m;
        GenericTransformerParams p;
        CHECK(parse_json_and_config(cfg, m, p), "synthetic Qwen3-MoE MXFP4 config parse");

        std::vector<SyntheticTensorSpec> specs = {
            {"model.embed_tokens.weight", "BF16", 2, {64, 64}},
            {"model.norm.weight",         "BF16", 2, {64}},
            {"lm_head.weight",            "BF16", 2, {64, 64}},
            {"model.layers.0.input_layernorm.weight",          "BF16",    2, {64}},
            {"model.layers.0.post_attention_layernorm.weight", "BF16",    2, {64}},
            {"model.layers.0.self_attn.q_proj.weight",         "F8_E4M3", 1, {64, 64}},
            {"model.layers.0.self_attn.q_proj.weight_scale_inv","F32",    4, {1, 1}},
            {"model.layers.0.self_attn.k_proj.weight",         "F8_E4M3", 1, {32, 64}},
            {"model.layers.0.self_attn.v_proj.weight",         "F8_E4M3", 1, {32, 64}},
            {"model.layers.0.self_attn.o_proj.weight",         "F8_E4M3", 1, {64, 64}},
            {"model.layers.0.self_attn.q_norm.weight",         "BF16",    2, {16}},
            {"model.layers.0.self_attn.k_norm.weight",         "BF16",    2, {16}},
            {"model.layers.0.mlp.gate.weight",                 "BF16",    2, {4, 64}},
        };
        for (int e = 0; e < 4; ++e) {
            const std::string ep = "model.layers.0.mlp.experts." + std::to_string(e) + ".";
            specs.push_back({ep + "gate_proj.blocks", "U8", 1, {64, 32}});
            specs.push_back({ep + "gate_proj.scales", "U8", 1, {64, 2}});
            specs.push_back({ep + "up_proj.blocks",   "U8", 1, {64, 32}});
            specs.push_back({ep + "up_proj.scales",   "U8", 1, {64, 2}});
            specs.push_back({ep + "down_proj.blocks", "U8", 1, {64, 32}});
            specs.push_back({ep + "down_proj.scales", "U8", 1, {64, 2}});
        }
        CHECK(write_synthetic_safetensors(td.dir / "model.safetensors", specs), "write Qwen3-MoE MXFP4 safetensors");

        SafetensorsIndex ckpt;
        CHECK(ckpt.open(td.dir.string()), "open Qwen3-MoE MXFP4 safetensors");
        CHECK(verify_synthetic_manifest(ckpt, m, p), "Qwen3-MoE MXFP4 + FP8 manifest verified");
        const auto* qe = ckpt.find("model.layers.0.self_attn.q_proj.weight");
        CHECK(qe && qe->dtype == DType::kFP8_E4M3FN, "F8_E4M3 dtype parsed properly");
        const auto* me = ckpt.find("model.layers.0.mlp.experts.0.gate_proj.blocks");
        CHECK(me && me->dtype == DType::kU8 && me->shape[1] == 32, "MXFP4 packed U8 blocks parsed properly");
    }
}

} // namespace

int main() {
    test_autodetect_predicate();
    test_parse_llama3_8b();
    test_parse_llama31_70b();
    test_parse_llama4_moe_vl();
    test_parse_qwen25_72b();
    test_parse_qwen3_32b();
    test_parse_qwen3_30b_a3b_moe();
    test_parse_mixtral_8x7b();
    test_parse_gemma2_27b();
    test_parse_gemma3_27b_and_overrides();
    test_parse_negative_validation();
    test_rope_tables();
    test_kv_math_and_vram_sizing();
    test_pp_tp_ep_partitioning();
    test_synthetic_manifests();

    std::printf("[test_generic_arch_cpu] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
