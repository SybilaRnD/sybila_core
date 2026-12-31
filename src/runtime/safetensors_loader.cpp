#include "sybila/config.hpp"
#include "sybila/runtime.hpp"
#include "runtime/mini_json.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <string>
#include <vector>

#ifdef __linux__
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace sybila {

namespace {

using json::JsonValue;

bool file_exists(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    return ifs.good();
}

DType parse_st_dtype(const std::string& s) noexcept {
    if (s == "BF16")    return DType::kBF16;
    if (s == "F32")     return DType::kFP32;
    if (s == "F16")     return DType::kFP16;
    if (s == "F8_E4M3") return DType::kFP8_E4M3FN;
    if (s == "F8_E8M0") return DType::kU8;
    if (s == "U8")      return DType::kU8;
    if (s == "I8")      return DType::kI8;
    if (s == "I32")     return DType::kI32;
    if (s == "I64")     return DType::kI64;
    return DType::kUnknown;
}

// IEEE-754 F32 -> OCP E4M3FN U8 (exact match to torch.float8_e4m3fn, round-to-nearest-even!)
uint8_t f32_to_e4m3fn_u8(float x) noexcept {
    if (!(x == x)) return 0x7Fu; // NaN
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    float ax = std::fabs(x);
    if (ax == 0.0f) return sign;
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);

    int exp = 0;
    (void)std::frexp(ax, &exp); // ax = m * 2^exp, m in [0.5, 1)
    const int e_unbiased = exp - 1;
    if (e_unbiased < -6) {
        // Subnormal: multiples of 2^-9 -> code 0..7
        const int mant = static_cast<int>(std::nearbyint(ax * 512.0f));
        if (mant <= 0) return sign;
        if (mant >= 8) return static_cast<uint8_t>(sign | 0x08u); // rounded up to min normal
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(mant));
    }
    const int biased_e = e_unbiased + 7; // in [1..15]
    const float scaled = std::ldexp(ax, 3 - e_unbiased); // in [8, 16)
    int q = static_cast<int>(std::nearbyint(scaled));    // 8..16
    int fe = biased_e;
    int fm = q - 8;
    if (fm >= 8) {
        fm = 0;
        fe += 1;
    }
    if (fe >= 15 && fm >= 7) {
        // Max finite E4M3FN is 0x7E (448.0), 0x7F is NaN!
        fe = 15;
        fm = 6;
    }
    return static_cast<uint8_t>(sign | ((fe & 0xF) << 3) | (fm & 0x7));
}

#ifdef __linux__
bool pread_exact(int fd, void* dst, uint64_t bytes, uint64_t offset) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    uint64_t got = 0;
    while (got < bytes) {
        const size_t chunk = static_cast<size_t>(
            std::min<uint64_t>(bytes - got, 1ULL << 30));
        ssize_t r = ::pread(fd, p + got, chunk, static_cast<off_t>(offset + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += static_cast<uint64_t>(r);
    }
    return true;
}
#endif

void parse_nemochonk_params(const JsonValue& root, ModelManifest& out) {
    out.family         = ModelFamily::kNemoChonk;
    out.tokenizer_kind = TokenizerKind::kTekken;
    out.residual_kind  = ResidualKind::kWideResidual3;
    out.spec_mode      = SpecMode::kMtp;
    out.arch_name      = "MistralLarge5ForCausalLM";
    out.model_type     = "nemochonk_mistral5";

    if (const auto* v = root.get("vocab_size"))              out.vocab_size = v->as_int(262144);
    if (const auto* v = root.get("dim"))                     out.hidden_size = v->as_int(3072);
    if (const auto* v = root.get("n_layers"))                out.num_layers = v->as_int(72);
    if (const auto* v = root.get("max_position_embeddings")) {
        out.max_position_embeddings = v->as_int(1048576);
    } else if (const auto* v2 = root.get("max_seq_len")) {
        out.max_position_embeddings = v2->as_int(1048576);
    }
    if (const auto* v = root.get("norm_eps"))                out.rms_norm_eps = v->as_float(1.0e-5f);
    if (const auto* v = root.get("rope_theta"))              out.rope_theta = v->as_float(10000.0f);
    if (const auto* v = root.get("tied_embeddings"))         out.tied_embeddings = v->as_bool(false);
    if (const auto* v = root.get("unemb_logits_in_fp32"))    out.unemb_logits_in_fp32 = v->as_bool(true);

    out.num_blocks     = kNemoChonkNumBlocks;
    out.bos_token_id   = 1;
    out.eos_token_id   = 2;
    out.eos_token_ids  = {2};
    out.pad_token_id   = 11;
    out.think_start_id = 34;
    out.think_end_id   = 35;

    auto& nc = out.nemochonk;
    if (const auto* v = root.get("hidden_dim"))                    nc.dense_inter_size = v->as_int(12288);
    if (const auto* v = root.get("n_heads"))                       nc.dsa_n_heads = v->as_int(16);
    if (const auto* v = root.get("n_kv_heads"))                    nc.dsa_n_kv_heads = v->as_int(1);
    if (const auto* v = root.get("head_dim"))                      nc.dsa_head_dim = v->as_int(256);
    if (const auto* v = root.get("squared_relu_tanh_clamp_scale")) nc.clamp_relu2_scale = v->as_float(16.0f);
    if (const auto* v = root.get("hybrid_layer_pattern"); v && v->is_string()) {
        nc.hybrid_layer_pattern = v->as_string();
    }

    if (const auto* gdp = root.get("gdp"); gdp && gdp->is_object()) {
        if (const auto* v = gdp->get("n_qk_heads"))      nc.gdp_n_heads = v->as_int(24);
        if (const auto* v = gdp->get("qk_head_dim"))     nc.gdp_qk_head_dim = v->as_int(128);
        if (const auto* v = gdp->get("v_head_dim"))      nc.gdp_v_head_dim = v->as_int(64);
        if (const auto* v = gdp->get("num_householder")) nc.gdp_num_hh = v->as_int(3);
        if (const auto* v = gdp->get("conv_kernel_size")) nc.gdp_conv_kernel = v->as_int(4);
    }

    if (const auto* dsa = root.get("dsa"); dsa && dsa->is_object()) {
        if (const auto* v = dsa->get("topk"))         nc.dsa_topk = v->as_int(2048);
        if (const auto* v = dsa->get("n_heads"))      nc.dsa_idx_n_heads = v->as_int(4);
        if (const auto* v = dsa->get("head_dim"))     nc.dsa_idx_head_dim = v->as_int(128);
        if (const auto* v = dsa->get("norm_eps"))     nc.dsa_idx_norm_eps = v->as_float(1.0e-6f);
        if (const auto* v = dsa->get("fp8_indexer"))  nc.dsa_fp8_indexer = v->as_bool(true);
        if (const auto* v = dsa->get("fp8_kv_cache")) nc.dsa_fp8_kv_cache = v->as_bool(true);
    }

    if (const auto* moe = root.get("moe"); moe && moe->is_object()) {
        if (const auto* v = moe->get("num_experts"))         nc.num_experts = v->as_int(512);
        if (const auto* v = moe->get("num_experts_per_tok")) nc.num_experts_per_tok = v->as_int(10);
        if (const auto* v = moe->get("expert_latent_dim"))   nc.moe_latent_dim = v->as_int(768);
        if (const auto* v = moe->get("expert_hidden_dim"))   nc.moe_inter_size = v->as_int(4096);
        if (const auto* v = moe->get("routed_scale"))        nc.routed_scale = v->as_float(3.16f);
        if (const auto* v = moe->get("shortcut_moe_pos1"))   nc.shortcut_moe_pos1 = v->as_bool(true);
    }

    if (const auto* res = root.get("residual"); res && res->is_object()) {
        if (const auto* wr = res->get("wide_residual"); wr && wr->is_object()) {
            if (const auto* v = wr->get("num_residuals")) nc.wide_num_residuals = v->as_int(3);
            if (const auto* ret = wr->get("retention"); ret && ret->is_object()) {
                if (const auto* v = ret->get("max_forget")) nc.wide_max_forget = v->as_float(0.1f);
            }
        }
    }

    if (const auto* mtp = root.get("mtp"); mtp && mtp->is_object()) {
        if (const auto* v = mtp->get("n_layers")) nc.mtp_n_layers = v->as_int(1);
        if (const auto* v = mtp->get("depth"))    nc.mtp_depth = v->as_int(3);
        if (const auto* mdsa = mtp->get("dsa"); mdsa && mdsa->is_object()) {
            if (const auto* v = mdsa->get("fp8_kv_cache")) nc.mtp_fp8_kv_cache = v->as_bool(false);
            if (const auto* v = mdsa->get("fp8_indexer"))  nc.mtp_fp8_indexer = v->as_bool(true);
        }
    }

    if (const auto* vis = root.get("vision_encoder"); vis && vis->is_object()) {
        out.has_vision = true;
        if (const auto* v = vis->get("image_token_id"))       out.image_token_id = v->as_int(10);
        if (const auto* v = vis->get("image_break_token_id")) nc.image_break_id = v->as_int(12);
        if (const auto* v = vis->get("image_end_token_id"))   nc.image_end_id = v->as_int(13);
        if (const auto* v = vis->get("num_hidden_layers"))    nc.vision_depth = v->as_int(30);
        if (const auto* v = vis->get("hidden_size"))          nc.vision_hidden = v->as_int(2048);
        if (const auto* v = vis->get("num_attention_heads"))  nc.vision_heads = v->as_int(16);
        if (const auto* v = vis->get("intermediate_size"))    nc.vision_inter = v->as_int(6144);
        if (const auto* v = vis->get("patch_size"))           nc.vision_patch_size = v->as_int(14);
        if (const auto* v = vis->get("spatial_merge_size"))   nc.vision_merge_size = v->as_int(2);
        if (const auto* v = vis->get("max_image_size"))       nc.vision_max_size = v->as_int(1540);
    }
}

void parse_qwen4_config(const JsonValue& root, ModelManifest& out) {
    out.family         = ModelFamily::kQwen4;
    out.tokenizer_kind = TokenizerKind::kTiktoken;
    out.residual_kind  = ResidualKind::kHyperConnection4;
    out.spec_mode      = SpecMode::kMtp;
    out.model_type     = "qwen4_moe";
    out.arch_name      = "Qwen4MoeForConditionalGeneration";

    if (const auto* archs = root.get("architectures"); archs && archs->is_array() && !archs->aval.empty()) {
        out.arch_name = archs->aval[0].as_string();
    }
    if (const auto* v = root.get("image_token_id"))        out.image_token_id = v->as_int(248056);
    if (const auto* v = root.get("vision_start_token_id")) out.qwen4.vision_start_id = v->as_int(248053);
    if (const auto* v = root.get("vision_end_token_id"))   out.qwen4.vision_end_id = v->as_int(248054);

    const JsonValue& tc = (root.get("text_config") && root.get("text_config")->is_object())
        ? *root.get("text_config") : root;

    if (const auto* v = tc.get("vocab_size"))              out.vocab_size = v->as_int(248320);
    if (const auto* v = tc.get("hidden_size"))             out.hidden_size = v->as_int(2048);
    if (const auto* v = tc.get("num_hidden_layers"))       out.num_layers = v->as_int(40);
    out.num_blocks = out.num_layers;
    if (const auto* v = tc.get("max_position_embeddings")) out.max_position_embeddings = v->as_int(1048576);
    if (const auto* v = tc.get("rms_norm_eps"))            out.rms_norm_eps = v->as_float(1.0e-6f);
    if (const auto* v = tc.get("bos_token_id"))            out.bos_token_id = v->as_int(248044);
    if (const auto* v = tc.get("eos_token_id")) {
        if (v->is_array() && !v->aval.empty()) {
            out.eos_token_id = v->aval[0].as_int(248044);
        } else {
            out.eos_token_id = v->as_int(248044);
        }
    } else {
        out.eos_token_id = 248044;
    }
    if (const auto* v = tc.get("tie_word_embeddings"))     out.tied_embeddings = v->as_bool(false);
    out.think_start_id = 248068;
    out.think_end_id   = 248069;

    out.eos_token_ids.clear();
    auto push_q4_eos = [&](int32_t id) {
        if (id < 0) return;
        for (int32_t x : out.eos_token_ids) {
            if (x == id) return;
        }
        out.eos_token_ids.push_back(id);
    };
    push_q4_eos(out.qwen4.im_end_id); // 248046 (<|im_end|>)
    if (const auto* ev = tc.get("eos_token_id"); ev && ev->is_array()) {
        for (const auto& item : ev->aval) push_q4_eos(item.as_int(-1));
    }
    push_q4_eos(out.eos_token_id);    // 248044 (<|endoftext|>)

    auto& q4 = out.qwen4;
    if (const auto* v = tc.get("hc_count"))                      q4.hc_count = v->as_int(4);
    if (const auto* v = tc.get("hc_lowrank"))                    q4.hc_lowrank = v->as_int(256);
    if (const auto* v = tc.get("full_attention_interval"))       q4.full_attn_interval = v->as_int(4);
    if (const auto* v = tc.get("linear_num_key_heads"))          q4.gdn_k_heads = v->as_int(16);
    if (const auto* v = tc.get("linear_num_value_heads"))        q4.gdn_v_heads = v->as_int(32);
    if (const auto* v = tc.get("linear_key_head_dim"))           q4.gdn_head_dim = v->as_int(128);
    if (const auto* v = tc.get("linear_conv_kernel_dim"))        q4.gdn_conv_kernel = v->as_int(4);
    if (const auto* v = tc.get("num_attention_heads"))           q4.attn_q_heads = v->as_int(16);
    if (const auto* v = tc.get("num_key_value_heads"))           q4.attn_kv_heads = v->as_int(2);
    if (const auto* v = tc.get("head_dim"))                      q4.attn_head_dim = v->as_int(256);
    if (const auto* v = tc.get("partial_rotary_factor"))         q4.partial_rotary = v->as_float(0.25f);
    q4.attn_rotary_dim = static_cast<int>(std::lround(q4.attn_head_dim * q4.partial_rotary));
    if (const auto* v = tc.get("indexer_budget"))                q4.qsa_budget = v->as_int(2048);
    if (const auto* v = tc.get("indexer_compress_ratio"))        q4.qsa_compress_ratio = v->as_int(4);
    if (const auto* v = tc.get("indexer_n_heads"))               q4.qsa_idx_q_heads = v->as_int(4);
    if (const auto* v = tc.get("indexer_kv_heads"))              q4.qsa_idx_kv_heads = v->as_int(1);
    if (const auto* v = tc.get("indexer_head_dim"))              q4.qsa_idx_head_dim = v->as_int(128);
    if (const auto* v = tc.get("num_experts"))                   q4.num_experts = v->as_int(256);
    if (const auto* v = tc.get("num_experts_per_tok"))           q4.num_experts_per_tok = v->as_int(8);
    if (const auto* v = tc.get("norm_topk_prob"))                q4.norm_topk_prob = v->as_bool(true);
    if (const auto* v = tc.get("moe_intermediate_size"))         q4.moe_inter_size = v->as_int(512);
    if (const auto* v = tc.get("shared_expert_intermediate_size")) q4.shared_inter_size = v->as_int(512);
    if (const auto* v = tc.get("ngram_size"))                    q4.ple_ngram_size = v->as_int(3);
    if (const auto* v = tc.get("heads_per_ngram"))               q4.ple_heads_per_ng = v->as_int(8);
    if (const auto* v = tc.get("split_ngram_parts"))             q4.ple_num_shards = v->as_int(128);
    if (const auto* v = tc.get("ple_conv_kernel_size"))          q4.ple_conv_kernel = v->as_int(4);
    if (const auto* v = tc.get("mtp_num_hidden_layers"))         q4.mtp_num_layers = v->as_int(1);

    if (const auto* lt = tc.get("layer_types"); lt && lt->is_array()) {
        int lin = 0, full = 0;
        for (const auto& item : lt->aval) {
            if (item.as_string() == "full_attention") ++full;
            else ++lin;
        }
        q4.num_linear_layers = lin;
        q4.num_full_layers   = full;
    }

    if (const auto* rp = tc.get("rope_parameters"); rp && rp->is_object()) {
        if (const auto* v = rp->get("rope_theta")) out.rope_theta = v->as_float(10000000.0f);
        if (const auto* ms = rp->get("mrope_section"); ms && ms->is_array() && ms->aval.size() == 3) {
            q4.mrope_section[0] = ms->aval[0].as_int(11);
            q4.mrope_section[1] = ms->aval[1].as_int(11);
            q4.mrope_section[2] = ms->aval[2].as_int(10);
        }
    } else {
        out.rope_theta = 10000000.0f;
    }

    if (const auto* ple_ids = tc.get("ple_layer_ids"); ple_ids && ple_ids->is_array() && !ple_ids->aval.empty()) {
        const int lid_1idx = ple_ids->aval[0].as_int(2);
        q4.ple_layer_idx = (lid_1idx > 0) ? (lid_1idx - 1) : 1;
    }

    if (const auto* vis = root.get("vision_config"); vis && vis->is_object()) {
        out.has_vision = true;
        if (const auto* v = vis->get("depth"))              q4.vision_depth = v->as_int(27);
        if (const auto* v = vis->get("hidden_size"))        q4.vision_hidden = v->as_int(1152);
        if (const auto* v = vis->get("num_heads"))          q4.vision_heads = v->as_int(16);
        if (const auto* v = vis->get("intermediate_size"))  q4.vision_inter = v->as_int(4304);
        if (const auto* v = vis->get("patch_size"))         q4.vision_patch_size = v->as_int(16);
        if (const auto* v = vis->get("spatial_merge_size")) q4.vision_merge_size = v->as_int(2);
        if (q4.vision_heads > 0) q4.vision_head_dim = q4.vision_hidden / q4.vision_heads;
    }
}

void parse_dsv41_config(const JsonValue& root, ModelManifest& out) {
    out.family         = ModelFamily::kDsv41;
    out.tokenizer_kind = TokenizerKind::kHfBpe;
    out.residual_kind  = ResidualKind::kHyperConnection4;
    out.spec_mode      = SpecMode::kDspark;
    out.model_type     = "deepseek_v41";
    out.arch_name      = "DeepseekV41ForCausalLM";

    if (const auto* archs = root.get("architectures"); archs && archs->is_array() && !archs->aval.empty()) {
        out.arch_name = archs->aval[0].as_string();
    }
    if (const auto* v = root.get("bos_token_id"))   out.bos_token_id = v->as_int(0);
    if (const auto* v = root.get("eos_token_id")) {
        if (v->is_array() && !v->aval.empty()) {
            out.eos_token_id = v->aval[0].as_int(1);
        } else {
            out.eos_token_id = v->as_int(1);
        }
    } else {
        out.eos_token_id = 1;
    }
    out.eos_token_ids.clear();
    auto push_ds_eos = [&](int32_t id) {
        if (id < 0) return;
        for (int32_t x : out.eos_token_ids) {
            if (x == id) return;
        }
        out.eos_token_ids.push_back(id);
    };
    if (const auto* ev = root.get("eos_token_id"); ev && ev->is_array()) {
        for (const auto& item : ev->aval) push_ds_eos(item.as_int(-1));
    }
    push_ds_eos(out.eos_token_id);
    if (const auto* v = root.get("pad_token_id"))   out.pad_token_id = v->as_int(2);
    if (const auto* v = root.get("image_token_id")) out.image_token_id = v->as_int(129264);

    const JsonValue& tc = (root.get("text_config") && root.get("text_config")->is_object())
        ? *root.get("text_config") : root;

    if (const auto* v = tc.get("vocab_size"))              out.vocab_size = v->as_int(129280);
    if (const auto* v = tc.get("hidden_size"))             out.hidden_size = v->as_int(5120);
    if (const auto* v = tc.get("num_hidden_layers"))       out.num_layers = v->as_int(40);
    out.num_blocks = out.num_layers;
    if (const auto* v = tc.get("max_position_embeddings")) out.max_position_embeddings = v->as_int(1048576);
    if (const auto* v = tc.get("rms_norm_eps"))            out.rms_norm_eps = v->as_float(1.0e-20f);
    if (const auto* v = tc.get("rope_theta"))              out.rope_theta = v->as_float(10000.0f);
    if (const auto* v = tc.get("tie_word_embeddings"))     out.tied_embeddings = v->as_bool(false);

    auto& ds = out.dsv41;
    ds.num_target_layers = out.num_layers;
    if (const auto* v = tc.get("num_nextn_predict_layers"))   ds.num_mtp_layers = v->as_int(3);
    if (const auto* v = tc.get("num_attention_heads"))        ds.num_heads = v->as_int(64);
    if (const auto* v = tc.get("head_dim"))                   ds.head_dim = v->as_int(512);
    if (const auto* v = tc.get("qk_rope_head_dim"))           ds.rope_dim = v->as_int(64);
    ds.nope_dim = ds.head_dim - ds.rope_dim;
    if (const auto* v = tc.get("q_lora_rank"))                ds.q_lora_rank = v->as_int(1280);
    if (const auto* v = tc.get("o_lora_rank"))                ds.o_lora_rank = v->as_int(1024);
    if (const auto* v = tc.get("o_groups"))                   ds.o_groups = v->as_int(8);
    if (const auto* v = tc.get("sliding_window"))             ds.sliding_window = v->as_int(128);
    if (const auto* v = tc.get("compress_rope_theta"))        ds.compress_rope_theta = v->as_float(160000.0f);
    if (const auto* v = tc.get("n_routed_experts"))           ds.n_routed_experts = v->as_int(384);
    if (const auto* v = tc.get("n_shared_experts"))           ds.n_shared_experts = v->as_int(1);
    if (const auto* v = tc.get("num_experts_per_tok"))        ds.num_experts_per_tok = v->as_int(6);
    if (const auto* v = tc.get("moe_intermediate_size"))      ds.moe_inter_size = v->as_int(2304);
    if (const auto* v = tc.get("routed_scaling_factor"))      ds.routed_scale = v->as_float(1.5f);
    if (const auto* v = tc.get("swiglu_limit"))               ds.swiglu_limit = v->as_float(10.0f);
    if (const auto* v = tc.get("hc_mult"))                    ds.hc_mult = v->as_int(4);
    if (const auto* v = tc.get("hc_sinkhorn_iters"))          ds.hc_sinkhorn_iters = v->as_int(20);
    if (const auto* v = tc.get("hc_eps"))                     ds.hc_eps = v->as_float(1.0e-6f);
    if (const auto* v = tc.get("index_n_heads"))              ds.index_n_heads = v->as_int(32);
    if (const auto* v = tc.get("index_head_dim"))             ds.index_head_dim = v->as_int(128);
    if (const auto* v = tc.get("index_topk"))                 ds.index_topk = v->as_int(512);
    if (const auto* v = tc.get("candidate_source_layer_id"))  ds.candidate_source_layer = v->as_int(20);
    if (const auto* v = tc.get("candidate_topk_blocks"))      ds.candidate_topk_blocks = v->as_int(2048);
    if (const auto* v = tc.get("candidate_block_size"))       ds.candidate_block_size = v->as_int(8);
    if (const auto* v = tc.get("dspark_block_size"))          ds.dspark_block_size = v->as_int(5);
    if (const auto* v = tc.get("dspark_noise_token_id"))      ds.dspark_noise_token_id = v->as_int(128799);
    if (const auto* v = tc.get("dspark_markov_rank"))         ds.dspark_markov_rank = v->as_int(256);
    if (const auto* v = tc.get("dspark_n_routed_experts"))    ds.dspark_n_routed_experts = v->as_int(128);
    if (const auto* v = tc.get("dspark_num_experts_per_tok")) ds.dspark_num_experts_per_tok = v->as_int(3);
    if (const auto* v = tc.get("engram_max_ngram_size"))      ds.engram_max_ngram = v->as_int(4);
    if (const auto* v = tc.get("engram_n_heads"))             ds.engram_n_heads = v->as_int(8);
    if (const auto* v = tc.get("engram_head_dim"))            ds.engram_head_dim = v->as_int(256);
    if (const auto* v = tc.get("engram_pad_token_id"))        ds.engram_pad_token_id = v->as_int(2);
    if (const auto* v = tc.get("engram_compressed_vocab_size")) ds.engram_compressed_vocab = v->as_int(99092);

    if (const auto* rs = tc.get("rope_scaling"); rs && rs->is_object()) {
        if (const auto* v = rs->get("factor"))                          ds.yarn_factor = v->as_float(16.0f);
        if (const auto* v = rs->get("beta_fast"))                       ds.yarn_beta_fast = v->as_float(32.0f);
        if (const auto* v = rs->get("beta_slow"))                       ds.yarn_beta_slow = v->as_float(1.0f);
        if (const auto* v = rs->get("original_max_position_embeddings")) ds.yarn_orig_max_pos = v->as_int(65536);
    }

    if (const auto* cr = tc.get("compress_ratios"); cr && cr->is_array()) {
        for (size_t i = 0; i < cr->aval.size() && i < ds.compress_ratios.size(); ++i) {
            ds.compress_ratios[i] = cr->aval[i].as_int(0);
        }
    }
    if (const auto* kvs = tc.get("kv_source_layer_ids"); kvs && kvs->is_array()) {
        for (size_t i = 0; i < kvs->aval.size() && i < ds.kv_source_layer_ids.size(); ++i) {
            ds.kv_source_layer_ids[i] = kvs->aval[i].as_int(0);
        }
    }
    if (const auto* idxs = tc.get("index_source_layer_ids"); idxs && idxs->is_array()) {
        for (size_t i = 0; i < idxs->aval.size() && i < ds.index_source_layer_ids.size(); ++i) {
            ds.index_source_layer_ids[i] = idxs->aval[i].as_int(0);
        }
    }
    if (const auto* eids = tc.get("engram_layer_ids"); eids && eids->is_array()) {
        for (size_t i = 0; i < eids->aval.size() && i < ds.engram_layer_ids.size(); ++i) {
            ds.engram_layer_ids[i] = eids->aval[i].as_int(0);
        }
    }
    if (const auto* en = tc.get("engram_num_embeddings"); en && en->is_array()) {
        for (size_t i = 0; i < en->aval.size() && i < ds.engram_num_embeddings.size(); ++i) {
            ds.engram_num_embeddings[i] = en->aval[i].as_i64(0);
        }
    }
    if (const auto* dtl = tc.get("dspark_target_layer_ids"); dtl && dtl->is_array()) {
        for (size_t i = 0; i < dtl->aval.size() && i < ds.dspark_target_layers.size(); ++i) {
            ds.dspark_target_layers[i] = dtl->aval[i].as_int(0);
        }
    }

    if (const auto* vis = root.get("vision_config"); vis && vis->is_object()) {
        out.has_vision = true;
        if (const auto* v = vis->get("num_hidden_layers"))   ds.vision_depth = v->as_int(32);
        if (const auto* v = vis->get("hidden_size"))         ds.vision_hidden = v->as_int(1024);
        if (const auto* v = vis->get("num_attention_heads")) ds.vision_heads = v->as_int(16);
        if (const auto* v = vis->get("intermediate_size"))   ds.vision_inter = v->as_int(2816);
        if (const auto* v = vis->get("patch_size"))          ds.vision_patch_size = v->as_int(14);
        if (const auto* v = vis->get("downsample_ratio"))    ds.vision_downsample = v->as_int(3);
        if (const auto* v = vis->get("max_image_tokens"))    ds.vision_max_tokens = v->as_int(1024);
        if (const auto* v = vis->get("min_pixels"))          ds.vision_min_pixels = v->as_int(295936);
    }
}

} // namespace

// ============================================================================
// ModelManifest::detect_and_load (Auto-detects NemoChonk / Qwen4 / DSV4.1!)
// ============================================================================

bool ModelManifest::detect_and_load(const std::string& model_dir,
                                    ModelManifest& out,
                                    std::string* err) {
    out = ModelManifest{};
    out.model_dir = model_dir;

    const std::string params_path = model_dir + "/params.json";
    const std::string config_path = model_dir + "/config.json";

    // 1. Mistral / NemoChonk format (`params.json` with `gdp` / `dsa` / `hybrid_layer_pattern`)
    if (file_exists(params_path)) {
        JsonValue root;
        std::string jerr;
        if (!json::parse_file(params_path, root, &jerr) || !root.is_object()) {
            if (err) *err = "Failed parsing params.json: " + jerr;
            return false;
        }
        if (root.get("gdp") != nullptr || root.get("dsa") != nullptr ||
            root.get("hybrid_layer_pattern") != nullptr) {
            parse_nemochonk_params(root, out);
            return true;
        }
    }

    // 2. HuggingFace `config.json` (Qwen4 or DeepSeek-V4.1)
    if (file_exists(config_path)) {
        JsonValue root;
        std::string jerr;
        if (!json::parse_file(config_path, root, &jerr) || !root.is_object()) {
            if (err) *err = "Failed parsing config.json: " + jerr;
            return false;
        }
        std::string mtype;
        if (const auto* mt = root.get("model_type"); mt && mt->is_string()) {
            mtype = mt->as_string();
        }
        std::string arch0;
        if (const auto* archs = root.get("architectures");
            archs && archs->is_array() && !archs->aval.empty() && archs->aval[0].is_string()) {
            arch0 = archs->aval[0].as_string();
        }

        if (mtype.find("qwen4") != std::string::npos ||
            arch0.find("Qwen4") != std::string::npos) {
            parse_qwen4_config(root, out);
            return true;
        }
        if (mtype.find("deepseek_v41") != std::string::npos ||
            arch0.find("DeepseekV41") != std::string::npos) {
            parse_dsv41_config(root, out);
            return true;
        }
        if (err) {
            *err = "Unrecognized model_type='" + mtype + "' arch='" + arch0 + "' in " + config_path;
        }
        return false;
    }

    if (err) *err = "Neither params.json nor config.json found in '" + model_dir + "'";
    return false;
}

// ============================================================================
// Hardened SafetensorsIndex (64-bit offsets, fstat, EINTR, overflow-safe!)
// ============================================================================

SafetensorsIndex::~SafetensorsIndex() {
    close_all();
}

void SafetensorsIndex::close_all() {
#ifdef __linux__
    for (auto& s : shards_) {
        if (s.fd >= 0) {
            ::close(s.fd);
            s.fd = -1;
        }
    }
#endif
    shards_.clear();
    tensors_.clear();
}

bool SafetensorsIndex::open(const std::string& model_dir, std::string* err) {
    close_all();

    std::vector<std::string> files;

    // 1. Prefer index json if present so we skip auxiliary files (e.g. edit.safetensors!)
    const std::string idx_candidates[] = {
        model_dir + "/consolidated.safetensors.index.json",
        model_dir + "/model.safetensors.index.json",
    };
    for (const auto& idx_path : idx_candidates) {
        if (!file_exists(idx_path)) continue;
        JsonValue idx_root;
        std::string jerr;
        if (json::parse_file(idx_path, idx_root, &jerr) && idx_root.is_object()) {
            if (const auto* wm = idx_root.get("weight_map"); wm && wm->is_object()) {
                std::set<std::string> uniq;
                for (const auto& kv : wm->oval) {
                    if (kv.second.is_string() && !kv.second.as_string().empty()) {
                        uniq.insert(model_dir + "/" + kv.second.as_string());
                    }
                }
                files.assign(uniq.begin(), uniq.end());
                break;
            }
        }
    }

    // 2. Fallback: scan directory for *.safetensors
    if (files.empty()) {
#ifdef __linux__
        DIR* dir = ::opendir(model_dir.c_str());
        if (!dir) {
            if (err) *err = "Cannot open directory '" + model_dir + "': " + std::strerror(errno);
            return false;
        }
        struct dirent* ent = nullptr;
        while ((ent = ::readdir(dir)) != nullptr) {
            std::string name(ent->d_name);
            if (name.size() > 12 && name.substr(name.size() - 12) == ".safetensors") {
                files.push_back(model_dir + "/" + name);
            }
        }
        ::closedir(dir);
        std::sort(files.begin(), files.end());
#endif
    }

    if (files.empty()) {
        if (err) *err = "No .safetensors files found in '" + model_dir + "'";
        return false;
    }

    shards_.resize(files.size());
    for (size_t si = 0; si < files.size(); ++si) {
        shards_[si].path = files[si];
        uint64_t file_size = 0;
        uint64_t hdr_len = 0;
        std::string hdr_json;

#ifdef __linux__
        int fd = ::open(files[si].c_str(), O_RDONLY);
        if (fd < 0) {
            if (err) *err = "open('" + files[si] + "') failed: " + std::strerror(errno);
            close_all();
            return false;
        }
        shards_[si].fd = fd;

        struct stat st_buf{};
        if (::fstat(fd, &st_buf) != 0 || st_buf.st_size < 8) {
            if (err) *err = "fstat failed or truncated shard '" + files[si] + "'";
            close_all();
            return false;
        }
        file_size = static_cast<uint64_t>(st_buf.st_size);
        shards_[si].file_size = file_size;

        if (!pread_exact(fd, &hdr_len, 8ULL, 0ULL)) {
            if (err) *err = "Failed reading 8B header length from '" + files[si] + "'";
            close_all();
            return false;
        }
        if (hdr_len == 0 || hdr_len > (256ULL << 20) || hdr_len > file_size - 8ULL) {
            if (err) *err = "Invalid safetensors header length in '" + files[si] + "'";
            close_all();
            return false;
        }
        hdr_json.resize(static_cast<size_t>(hdr_len));
        if (!pread_exact(fd, hdr_json.data(), hdr_len, 8ULL)) {
            if (err) *err = "Failed reading header JSON from '" + files[si] + "'";
            close_all();
            return false;
        }
#else
        std::ifstream ifs(files[si], std::ios::binary | std::ios::ate);
        if (!ifs) {
            if (err) *err = "Cannot open shard '" + files[si] + "'";
            close_all();
            return false;
        }
        const std::streamsize sz = ifs.tellg();
        if (sz < 8) {
            if (err) *err = "Truncated shard '" + files[si] + "'";
            close_all();
            return false;
        }
        file_size = static_cast<uint64_t>(sz);
        shards_[si].file_size = file_size;
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(&hdr_len), 8)) {
            if (err) *err = "Failed reading 8B header length from '" + files[si] + "'";
            close_all();
            return false;
        }
        if (hdr_len == 0 || hdr_len > (256ULL << 20) || hdr_len > file_size - 8ULL) {
            if (err) *err = "Invalid safetensors header length in '" + files[si] + "'";
            close_all();
            return false;
        }
        hdr_json.resize(static_cast<size_t>(hdr_len));
        if (!ifs.read(hdr_json.data(), static_cast<std::streamsize>(hdr_len))) {
            if (err) *err = "Failed reading header JSON from '" + files[si] + "'";
            close_all();
            return false;
        }
#endif
        const uint64_t data_base = 8ULL + hdr_len;
        shards_[si].data_base = data_base;

        JsonValue root;
        std::string jerr;
        if (!json::parse(hdr_json.data(), hdr_json.size(), root, &jerr) || !root.is_object()) {
            if (err) *err = "JSON header parse failed in '" + files[si] + "': " + jerr;
            close_all();
            return false;
        }

        for (const auto& kv : root.oval) {
            if (kv.first == "__metadata__") continue;
            const JsonValue& obj = kv.second;
            if (!obj.is_object()) continue;
            const JsonValue* jdt = obj.get("dtype");
            const JsonValue* jsh = obj.get("shape");
            const JsonValue* jof = obj.get("data_offsets");
            if (!jdt || !jsh || !jof ||
                !jdt->is_string() || !jsh->is_array() || !jof->is_array() ||
                jof->aval.size() != 2) {
                if (err) *err = "Malformed tensor entry '" + kv.first + "' in '" + files[si] + "'";
                close_all();
                return false;
            }

            // Audit Fix D6: strict 64-bit bounds + overflow checks on data_offsets!
            const uint64_t o0 = jof->aval[0].as_u64(UINT64_MAX);
            const uint64_t o1 = jof->aval[1].as_u64(UINT64_MAX);
            if (o0 == UINT64_MAX || o1 == UINT64_MAX || o1 < o0 ||
                o1 > (file_size - data_base)) {
                if (err) *err = "Out-of-bounds data_offsets for '" + kv.first + "' in '" + files[si] + "'";
                close_all();
                return false;
            }

            SafetensorEntry te;
            te.shard_idx   = static_cast<int>(si);
            te.dtype       = parse_st_dtype(jdt->as_string());
            te.file_offset = data_base + o0;
            te.byte_size   = o1 - o0;

            te.shape.reserve(jsh->aval.size());
            uint64_t prod = 1ULL;
            for (const auto& dim_v : jsh->aval) {
                const int64_t d = dim_v.as_i64(-1);
                if (d < 0) {
                    if (err) *err = "Negative dimension in tensor '" + kv.first + "'";
                    close_all();
                    return false;
                }
                te.shape.push_back(d);
                if (d == 0) {
                    prod = 0;
                } else if (prod > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(d)) {
                    if (err) *err = "Shape overflow in tensor '" + kv.first + "'";
                    close_all();
                    return false;
                } else {
                    prod *= static_cast<uint64_t>(d);
                }
            }

            // Verify byte_size matches shape * dtype_elem_bytes when dtype is known
            const size_t eb = dtype_elem_bytes(te.dtype);
            if (eb > 0 && !te.shape.empty()) {
                if (prod > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(eb) ||
                    prod * static_cast<uint64_t>(eb) != te.byte_size) {
                    if (err) *err = "Byte size mismatch for tensor '" + kv.first + "'";
                    close_all();
                    return false;
                }
            }

            tensors_.emplace(kv.first, std::move(te));
        }
    }

    return true;
}

bool SafetensorsIndex::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const SafetensorEntry* SafetensorsIndex::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return (it == tensors_.end()) ? nullptr : &it->second;
}

bool SafetensorsIndex::read_slice(const std::string& name,
                                  uint64_t rel_off,
                                  uint64_t bytes,
                                  void* dst,
                                  std::string* err) const {
    const SafetensorEntry* te = find(name);
    if (!te) {
        if (err) *err = "Tensor not found: " + name;
        return false;
    }
    if (te->shard_idx < 0 || static_cast<size_t>(te->shard_idx) >= shards_.size()) {
        if (err) *err = "Invalid shard index for tensor: " + name;
        return false;
    }
    // Overflow-safe range check (Audit Fix D6!)
    if (rel_off > te->byte_size || bytes > te->byte_size - rel_off) {
        if (err) *err = "Slice out of bounds for tensor: " + name;
        return false;
    }
    if (bytes == 0) return true;
    if (!dst) {
        if (err) *err = "Null destination buffer for tensor: " + name;
        return false;
    }

    const SafetensorShard& sh = shards_[static_cast<size_t>(te->shard_idx)];
    if (te->file_offset > sh.file_size ||
        rel_off > sh.file_size - te->file_offset ||
        bytes > sh.file_size - te->file_offset - rel_off) {
        if (err) *err = "File offset overflow for tensor: " + name;
        return false;
    }
    const uint64_t abs_off = te->file_offset + rel_off;

#ifdef __linux__
    if (sh.fd < 0 || !pread_exact(sh.fd, dst, bytes, abs_off)) {
        if (err) *err = "pread_exact failed for tensor: " + name;
        return false;
    }
    return true;
#else
    std::ifstream ifs(sh.path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "Failed opening shard for read: " + sh.path;
        return false;
    }
    ifs.seekg(static_cast<std::streamoff>(abs_off), std::ios::beg);
    if (!ifs.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes))) {
        if (err) *err = "Stream read failed for tensor: " + name;
        return false;
    }
    return true;
#endif
}

bool SafetensorsIndex::read_tensor_host(const std::string& name,
                                        std::vector<uint8_t>& out,
                                        std::string* err) const {
    const SafetensorEntry* te = find(name);
    if (!te) {
        if (err) *err = "Tensor not found: " + name;
        return false;
    }
    out.resize(static_cast<size_t>(te->byte_size));
    return read_slice(name, 0ULL, te->byte_size, out.data(), err);
}

bool SafetensorsIndex::load_tensor_gpu(const std::string& name,
                                       void* dev_ptr,
                                       uint64_t expected_bytes) const {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    const SafetensorEntry* te = find(name);
    if (!te || !dev_ptr) return false;
    if (expected_bytes > 0 && te->byte_size != expected_bytes) return false;
    std::vector<uint8_t> host(static_cast<size_t>(te->byte_size));
    if (!read_slice(name, 0ULL, te->byte_size, host.data())) return false;
    return hipMemcpy(dev_ptr, host.data(), host.size(), hipMemcpyHostToDevice) == hipSuccess;
#else
    (void)name; (void)dev_ptr; (void)expected_bytes;
    return false;
#endif
}

bool SafetensorsIndex::load_rows_gpu(const std::string& name,
                                     int64_t row_start,
                                     int64_t row_count,
                                     void* dev_ptr) const {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    const SafetensorEntry* te = find(name);
    if (!te || !dev_ptr || te->shape.empty() || row_start < 0 || row_count < 0) return false;
    const int64_t total_rows = te->shape[0];
    if (total_rows <= 0 || row_start > total_rows || row_count > total_rows - row_start) return false;
    const uint64_t row_bytes = te->byte_size / static_cast<uint64_t>(total_rows);
    const uint64_t rel_off   = static_cast<uint64_t>(row_start) * row_bytes;
    const uint64_t nbytes    = static_cast<uint64_t>(row_count) * row_bytes;
    std::vector<uint8_t> host(static_cast<size_t>(nbytes));
    if (!read_slice(name, rel_off, nbytes, host.data())) return false;
    return hipMemcpy(dev_ptr, host.data(), host.size(), hipMemcpyHostToDevice) == hipSuccess;
#else
    (void)name; (void)row_start; (void)row_count; (void)dev_ptr;
    return false;
#endif
}

// CPU reference OCP MXFP8 block-32 quantizer with safe UE8M0 in [0..254] (never 255 NaN!)
void SafetensorsIndex::quantize_bf16_to_mxfp8(
    const uint16_t* src_bf16,
    int64_t N,
    int64_t K,
    uint8_t* out_fp8_u8,
    uint8_t* out_scale_u8)
{
    const int64_t k_blocks = K / 32;
    for (int64_t n = 0; n < N; ++n) {
        const uint16_t* row = src_bf16 + n * K;
        uint8_t* dst_q = out_fp8_u8 + n * K;
        uint8_t* dst_s = out_scale_u8 + n * k_blocks;
        for (int64_t kb = 0; kb < k_blocks; ++kb) {
            float amax = 0.0f;
            float vals[32];
            for (int i = 0; i < 32; ++i) {
                const float v = bf16_to_f32_cpu(row[kb * 32 + i]);
                vals[i] = v;
                const float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            if (amax == 0.0f || !(amax == amax)) {
                dst_s[kb] = 0u;
                std::memset(dst_q + kb * 32, 0, 32);
                continue;
            }
            // Choose power-of-2 scale s = 2^(e_s - 127) such that amax / s <= 448.0f
            // i.e., e_unbiased >= ceil(log2(amax / 448.0f))
            const double needed = std::ceil(std::log2(static_cast<double>(amax) / 448.0));
            int biased = static_cast<int>(needed) + 127;
            if (biased < 1)   biased = 1;
            if (biased > 254) biased = 254; // strictly safe UE8M0 [0..254]!
            dst_s[kb] = static_cast<uint8_t>(biased);
            const float inv_scale = std::ldexp(1.0f, 127 - biased);
            for (int i = 0; i < 32; ++i) {
                dst_q[kb * 32 + i] = f32_to_e4m3fn_u8(vals[i] * inv_scale);
            }
        }
    }
}

} // namespace sybila
