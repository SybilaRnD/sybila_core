#include "sybila/presets.hpp"
#include "sybila/detail/proto_json.hpp"
#include "sybila/lora.hpp"
#include "tokenizer_common.hpp"
#include "runtime/mini_json.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <utility>

namespace sybila {

namespace {

using json::JsonValue;
using proto_detail::to_lower_ascii;
using tokenizer_detail::join_path;

bool read_file_to_string(const std::string& path, std::string& out) {
    return tokenizer_detail::read_file_to_string(path, out, 4 * 1024 * 1024);
}

bool resolve_preset_impl(
    const std::string& name,
    PresetConfig& out,
    std::string* err,
    const std::vector<std::string>& search_dirs,
    int depth);

bool parse_preset_json_impl(
    std::string_view json_text,
    PresetConfig& out,
    std::string* err,
    const std::vector<std::string>& search_dirs,
    int depth)
{
    if (depth > 4) {
        if (err) *err = "Preset 'extends' chain exceeds max depth (4)";
        return false;
    }
    JsonValue root;
    std::string perr;
    if (!json::parse(json_text.data(), json_text.size(), root, &perr) || !root.is_object()) {
        if (err) *err = "Invalid preset JSON: " + perr;
        return false;
    }
    if (const auto* jw = root.get("workers"); jw && jw->is_array()) {
        if (err) *err = "JSON contains a 'workers' array (gateway config, not an engine preset)";
        return false;
    }

    PresetConfig base;
    if (const auto* jext = root.get("extends"); jext && !jext->is_null()) {
        if (!jext->is_string() || jext->sval.empty()) {
            if (err) *err = "Preset 'extends' must be a non-empty string";
            return false;
        }
        std::string berr;
        if (!resolve_preset_impl(jext->sval, base, &berr, search_dirs, depth + 1)) {
            if (err) *err = "Preset 'extends' target '" + jext->sval + "' failed: " + berr;
            return false;
        }
    }

    PresetConfig ov;
    auto read_str = [&](const char* key, std::optional<std::string>& dst) -> bool {
        if (const auto* v = root.get(key); v && !v->is_null()) {
            if (!v->is_string()) { if (err) *err = std::string("Field '") + key + "' must be string"; return false; }
            dst = v->sval;
        }
        return true;
    };
    auto read_int = [&](const char* key, std::optional<int>& dst) -> bool {
        if (const auto* v = root.get(key); v && !v->is_null()) {
            if (!v->is_int() || v->is_u64_overflow || v->ival < INT_MIN || v->ival > INT_MAX) {
                if (err) *err = std::string("Field '") + key + "' must be 32-bit integer";
                return false;
            }
            dst = static_cast<int>(v->ival);
        }
        return true;
    };
    auto read_num = [&](const char* key, std::optional<double>& dst) -> bool {
        if (const auto* v = root.get(key); v && !v->is_null()) {
            if (!v->is_number()) {
                if (err) *err = std::string("Field '") + key + "' must be number";
                return false;
            }
            dst = v->as_double(0.0);
        }
        return true;
    };
    auto read_bool = [&](const char* key, std::optional<bool>& dst) -> bool {
        if (const auto* v = root.get(key); v && !v->is_null()) {
            if (!v->is_bool()) {
                if (err) *err = std::string("Field '") + key + "' must be boolean";
                return false;
            }
            dst = v->bval;
        }
        return true;
    };

    if (const auto* v = root.get("name"); v && v->is_string()) ov.name = v->sval;
    if (const auto* v = root.get("description"); v && v->is_string()) ov.description = v->sval;
    if (const auto* v = root.get("category"); v && v->is_string()) ov.category = v->sval;
    if (const auto* v = root.get("adaptive"); v && v->is_bool()) ov.is_adaptive_mode = v->bval;

    if (!read_str("model", ov.model_dir) || !read_str("model_dir", ov.model_dir)) return false;
    if (!read_str("opt_dir", ov.opt_dir)) return false;
    if (!read_str("kernel_backend", ov.kernel_backend)) return false;
    if (!read_str("served_model_name", ov.served_model_name)) return false;
    if (!read_str("host", ov.host)) return false;
    if (!read_int("port", ov.port)) return false;

    if (!read_int("tp", ov.tp_size) || !read_int("tp_size", ov.tp_size)) return false;
    if (!read_int("pp", ov.pp_size) || !read_int("pp_size", ov.pp_size)) return false;
    if (!read_int("dp", ov.dp_size) || !read_int("dp_size", ov.dp_size)) return false;
    if (!read_int("ep", ov.ep_size) || !read_int("ep_size", ov.ep_size)) return false;
    if (!read_int("spec_k", ov.spec_k) || !read_int("mtp_k", ov.spec_k)) return false;
    if (!read_int("max_batch_size", ov.max_batch_size) || !read_int("max_batch", ov.max_batch_size)) return false;
    if (!read_int("max_seq_len", ov.max_seq_len)) return false;
    if (!read_int("kv_pool_tokens", ov.kv_pool_tokens)) return false;
    if (!read_int("prefill_chunk_size", ov.prefill_chunk_size) || !read_int("prefill_chunk", ov.prefill_chunk_size)) return false;
    if (!read_int("prefix_cache_slots", ov.prefix_cache_slots)) return false;
    if (!read_num("cpu_offload_gib", ov.cpu_offload_gib)) return false;
    if (!read_int("burst_steps", ov.burst_steps) || !read_int("burst", ov.burst_steps)) return false;
    if (!read_int("http_workers", ov.http_workers)) return false;

    if (const auto* jdev = root.get("devices"); jdev && !jdev->is_null()) {
        std::vector<int> devs;
        if (jdev->is_array()) {
            for (const auto& item : jdev->aval) {
                if (!item.is_int() || item.is_u64_overflow || item.ival < 0 || item.ival > INT_MAX) {
                    if (err) *err = "Field 'devices' array elements must be non-negative 32-bit integers";
                    return false;
                }
                devs.push_back(static_cast<int>(item.ival));
            }
        } else if (jdev->is_string()) {
            std::stringstream ss(jdev->sval);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                size_t b = 0, e = tok.size();
                while (b < e && std::isspace(static_cast<unsigned char>(tok[b]))) ++b;
                while (e > b && std::isspace(static_cast<unsigned char>(tok[e - 1]))) --e;
                if (b == e) continue;
                int val = 0;
                for (size_t k = b; k < e; ++k) {
                    unsigned char c = static_cast<unsigned char>(tok[k]);
                    if (c < '0' || c > '9' || val > 10000) {
                        if (err) *err = "Field 'devices' CSV entries must be non-negative integers";
                        return false;
                    }
                    val = val * 10 + static_cast<int>(c - '0');
                }
                devs.push_back(val);
            }
        } else {
            if (err) *err = "Field 'devices' must be an int array or CSV string";
            return false;
        }
        ov.devices = std::move(devs);
    }

    if (!read_bool("enable_hipgraph", ov.enable_hipgraph) || !read_bool("hipgraph", ov.enable_hipgraph)) return false;
    if (!read_bool("enable_dual_stream", ov.enable_dual_stream) || !read_bool("dual_stream", ov.enable_dual_stream)) return false;
    if (!read_bool("enable_track_a_cumask", ov.enable_track_a_cumask)) return false;
    if (!read_int("track_a_main_cus", ov.track_a_main_cus)) return false;
    if (!read_bool("load_spec", ov.load_spec) || !read_bool("load_mtp", ov.load_spec)) return false;
    if (!read_bool("load_vision", ov.load_vision) || !read_bool("vision", ov.load_vision)) return false;
    if (!read_bool("load_ple", ov.load_ple)) return false;
    if (!read_bool("ple_on_host", ov.ple_on_host) || !read_bool("ple_host", ov.ple_on_host)) return false;
    if (!read_bool("load_engram", ov.load_engram)) return false;
    if (!read_bool("enable_hsaco", ov.enable_hsaco)) return false;
    if (!read_bool("kv_quant", ov.kv_quant)) return false;
    if (!read_bool("idx_fp8", ov.idx_fp8)) return false;
    if (!read_bool("enable_short_bypass", ov.enable_short_bypass)) return false;
    if (!read_bool("use_mxfp8_decode", ov.use_mxfp8_decode)) return false;
    if (!read_bool("quant_lm_head_mxfp8", ov.quant_lm_head_mxfp8)) return false;
    if (const auto* jql = root.get("quant_lm_head"); jql && !jql->is_null()) {
        if (!jql->is_string()) {
            if (err) *err = "Field 'quant_lm_head' must be string ('mxfp8' or 'bf16')";
            return false;
        }
        const std::string ql = to_lower_ascii(jql->sval);
        if (ql == "mxfp8") ov.quant_lm_head_mxfp8 = true;
        else if (ql == "bf16") ov.quant_lm_head_mxfp8 = false;
        else {
            if (err) *err = "Field 'quant_lm_head' must be 'mxfp8' or 'bf16'";
            return false;
        }
    }
    if (!read_int("vision_max_size", ov.vision_max_size)) return false;
    if (!read_bool("verbose", ov.verbose)) return false;

    auto read_float = [&](const char* key, std::optional<float>& dst) -> bool {
        if (const auto* v = root.get(key); v && !v->is_null()) {
            if (!v->is_number()) {
                if (err) *err = std::string("Field '") + key + "' must be number";
                return false;
            }
            dst = v->as_float(0.0f);
        }
        return true;
    };
    if (!read_float("default_temperature", ov.default_temperature)) return false;
    if (!read_float("default_top_p", ov.default_top_p)) return false;
    if (!read_int("default_top_k", ov.default_top_k)) return false;
    if (!read_float("default_min_p", ov.default_min_p)) return false;

    if (!read_int("max_loras", ov.max_loras)) return false;
    if (!read_int("max_lora_rank", ov.max_lora_rank)) return false;
    if (!read_str("lora_dir", ov.lora_dir)) return false;
    if (!read_str("lora_merge", ov.lora_merge_path) || !read_str("lora_merge_path", ov.lora_merge_path)) return false;
    if (const auto* jl = root.get("loras"); jl && !jl->is_null()) {
        std::vector<std::pair<std::string, std::string>> lvec;
        if (jl->is_object()) {
            for (const auto& [k, v] : jl->oval) {
                if (!v.is_string() || v.sval.empty() || !is_valid_lora_name(k)) {
                    if (err) *err = "Field 'loras' object entries must map valid adapter name -> non-empty path";
                    return false;
                }
                lvec.emplace_back(k, v.sval);
            }
        } else if (jl->is_array()) {
            for (const auto& item : jl->aval) {
                if (!item.is_string()) {
                    if (err) *err = "Field 'loras' array entries must be strings";
                    return false;
                }
                std::string ln, lp, lerr;
                if (!parse_lora_cli_spec(item.sval, ln, lp, &lerr)) {
                    if (err) *err = lerr;
                    return false;
                }
                lvec.emplace_back(std::move(ln), std::move(lp));
            }
        } else {
            if (err) *err = "Field 'loras' must be an object {name: path} or array of 'name=path'";
            return false;
        }
        ov.loras = std::move(lvec);
    }

    if (ov.cpu_offload_gib && (!std::isfinite(*ov.cpu_offload_gib) || *ov.cpu_offload_gib < 0.0 || *ov.cpu_offload_gib > 1048576.0)) {
        if (err) *err = "Preset cpu_offload_gib must be finite and in [0, 1048576]";
        return false;
    }
    if (ov.default_temperature && (!std::isfinite(*ov.default_temperature) || *ov.default_temperature < 0.0f)) {
        if (err) *err = "Preset default_temperature must be finite and >= 0";
        return false;
    }
    if (ov.default_top_p && (!std::isfinite(*ov.default_top_p) || *ov.default_top_p <= 0.0f || *ov.default_top_p > 1.0f)) {
        if (err) *err = "Preset default_top_p must be in (0, 1]";
        return false;
    }
    if (ov.default_min_p && (!std::isfinite(*ov.default_min_p) || *ov.default_min_p < 0.0f || *ov.default_min_p > 1.0f)) {
        if (err) *err = "Preset default_min_p must be in [0, 1]";
        return false;
    }

    // Validate PP/TP/DP/EP if specified
    if (ov.tp_size && !is_valid_parallel_degree(*ov.tp_size)) {
        if (err) *err = "Preset tp_size must be 1, 2, 4, or 8";
        return false;
    }
    if (ov.pp_size && !is_valid_parallel_degree(*ov.pp_size)) {
        if (err) *err = "Preset pp_size must be 1, 2, 4, or 8";
        return false;
    }
    if (ov.dp_size && !is_valid_parallel_degree(*ov.dp_size)) {
        if (err) *err = "Preset dp_size must be 1, 2, 4, or 8";
        return false;
    }
    if (ov.ep_size && !is_valid_parallel_degree(*ov.ep_size)) {
        if (err) *err = "Preset ep_size must be 1, 2, 4, or 8";
        return false;
    }

    if (root.get("extends")) {
        merge_preset_overlay(base, ov);
        if (!ov.name.empty()) base.name = ov.name;
        if (!ov.description.empty()) base.description = ov.description;
        if (!ov.category.empty()) base.category = ov.category;
        out = std::move(base);
    } else {
        out = std::move(ov);
    }
    {
        const int dp = out.dp_size.value_or(1);
        const int pp = out.pp_size.value_or(1);
        const int tp = out.tp_size.value_or(1);
        if (dp > 1 && pp > 1) {
            if (err) *err = "Preset cannot combine dp_size > 1 with pp_size > 1";
            return false;
        }
        if (dp > 1 && out.tp_size && (dp * tp > kMaxTp)) {
            if (err) *err = "Preset dp_size * tp_size exceeds max 8 GPUs";
            return false;
        }
        if (out.ep_size && *out.ep_size > 1 && out.tp_size) {
            const int ep = *out.ep_size;
            const bool ep_ok = (dp > 1) ? (ep == dp * tp || ep == dp) : (ep == tp);
            if (!ep_ok) {
                if (err) *err = "Preset ep_size (>1) must equal tp_size (DP=1) or dp_size*tp_size / dp_size (DP>1)";
                return false;
            }
        }
    }
    return true;
}

bool resolve_preset_impl(
    const std::string& name,
    PresetConfig& out,
    std::string* err,
    const std::vector<std::string>& search_dirs,
    int depth)
{
    if (depth > 4) {
        if (err) *err = "Preset 'extends' chain exceeds max depth (4)";
        return false;
    }
    if (name.empty()) {
        if (err) *err = "Empty preset name";
        return false;
    }
    if (name.find('/') != std::string::npos || name.find('\\') != std::string::npos ||
        name.find("..") != std::string::npos || name.find('\0') != std::string::npos) {
        if (err) *err = "Invalid preset name (path separators / '..' forbidden)";
        return false;
    }
    const std::string key = to_lower_ascii(name);

    // 1. Check profiles/<name>.json in search_dirs FIRST (allows JSON profiles & user overrides!)
    const auto dirs = search_dirs.empty() ? default_profile_search_dirs(nullptr) : search_dirs;
    for (const auto& d : dirs) {
        const std::string cand = join_path(d, name + ".json");
        std::string content;
        if (read_file_to_string(cand, content)) {
            if (!parse_preset_json_impl(content, out, err, dirs, depth)) return false;
            if (out.name.empty()) out.name = name;
            return true;
        }
        if (key != name) {
            const std::string cand_lower = join_path(d, key + ".json");
            if (read_file_to_string(cand_lower, content)) {
                if (!parse_preset_json_impl(content, out, err, dirs, depth)) return false;
                if (out.name.empty()) out.name = key;
                return true;
            }
        }
    }

    // 2. Fall back to built-in registry
    for (auto& p : builtin_presets()) {
        if (to_lower_ascii(p.name) == key) {
            out = std::move(p);
            return true;
        }
    }

    if (err) *err = "Unknown preset '" + name + "' (run --list-presets to view available presets)";
    return false;
}

} // namespace

std::vector<std::string> default_profile_search_dirs(const char* argv0) {
    std::vector<std::string> dirs;
    dirs.push_back("profiles");
    if (argv0 && argv0[0] != '\0') {
        std::string p(argv0);
        const size_t slash = p.find_last_of("/\\");
        if (slash != std::string::npos) {
            const std::string exe_dir = p.substr(0, slash);
            dirs.push_back(join_path(exe_dir, "profiles"));
            dirs.push_back(join_path(exe_dir, "../profiles"));
        }
    }
    dirs.push_back("../profiles");
    if (const char* env_dir = std::getenv("SYBILA_PROFILES_DIR"); env_dir && env_dir[0] != '\0') {
        dirs.push_back(env_dir);
    }
    return dirs;
}

std::vector<PresetConfig> builtin_presets() {
    std::vector<PresetConfig> list;
    list.reserve(4);

    // ------------------------------------------------------------------------
    // 4 Universal Hardware-/Path-Agnostic Adaptive Mode Presets
    // (Model-, path-, and device-specific profiles live solely in profiles/*.json!)
    // ------------------------------------------------------------------------
    {
        PresetConfig p;
        p.name                = "speed";
        p.category            = "mode";
        p.is_adaptive_mode    = true;
        p.description         = "Max single-stream tok/s (pp=1, max TP, MTP/DSPARK, HIPGraph+Burst=16, MXFP8)";
        p.pp_size             = 1;
        p.load_spec           = true;
        p.enable_hipgraph     = true;
        p.burst_steps         = 16;
        p.use_mxfp8_decode    = true;
        p.prefix_cache_slots  = 64;
        p.enable_dual_stream  = false;
        p.kv_quant            = true;
        p.idx_fp8             = true;
        p.enable_short_bypass = true;
        list.push_back(std::move(p));
    }
    {
        PresetConfig p;
        p.name                = "multiagent";
        p.category            = "mode";
        p.is_adaptive_mode    = true;
        p.description         = "Max aggregate & unique HBM KV (B=32, 1M ctx, auto PPxTP hybrid)";
        p.max_batch_size      = 32;
        p.max_seq_len         = 1048576;
        p.prefill_chunk_size  = 4096;
        p.prefix_cache_slots  = 64;
        p.load_spec           = true;
        p.enable_hipgraph     = true;
        p.burst_steps         = 16;
        p.use_mxfp8_decode    = true;
        p.enable_dual_stream  = false;
        p.kv_quant            = true;
        p.idx_fp8             = true;
        p.enable_short_bypass = true;
        list.push_back(std::move(p));
    }
    {
        PresetConfig p;
        p.name                = "longctx";
        p.category            = "mode";
        p.is_adaptive_mode    = true;
        p.description         = "1M context specialist (1M ctx, FP8/NVFP4 KV, chunk=4096, 64 GiB /dev/shm ARC)";
        p.max_seq_len         = 1048576;
        p.prefill_chunk_size  = 4096;
        p.prefix_cache_slots  = 64;
        p.cpu_offload_gib     = 64.0;
        p.kv_quant            = true;
        p.idx_fp8             = true;
        p.enable_short_bypass = true;
        p.load_spec           = true;
        p.enable_hipgraph     = true;
        p.burst_steps         = 16;
        p.use_mxfp8_decode    = true;
        p.enable_dual_stream  = false;
        list.push_back(std::move(p));
    }
    {
        PresetConfig p;
        p.name                = "debug";
        p.category            = "mode";
        p.is_adaptive_mode    = true;
        p.description         = "Eager deterministic debug (no HIPGraph, no MXFP8 decode, spec_k=0, burst=1, verbose)";
        p.enable_hipgraph     = false;
        p.use_mxfp8_decode    = false;
        p.load_spec           = false;
        p.spec_k              = 0;
        p.burst_steps         = 1;
        p.enable_dual_stream  = false;
        p.verbose             = true;
        list.push_back(std::move(p));
    }

    return list;
}

void merge_preset_overlay(PresetConfig& base, const PresetConfig& ov) {
    auto take = [](auto& dst, const auto& src) { if (src.has_value()) dst = src; };
    if (ov.is_adaptive_mode) base.is_adaptive_mode = true;
    take(base.model_dir,             ov.model_dir);
    take(base.opt_dir,               ov.opt_dir);
    take(base.kernel_backend,        ov.kernel_backend);
    take(base.served_model_name,     ov.served_model_name);
    take(base.host,                  ov.host);
    take(base.port,                  ov.port);
    take(base.tp_size,               ov.tp_size);
    take(base.pp_size,               ov.pp_size);
    take(base.dp_size,               ov.dp_size);
    take(base.ep_size,               ov.ep_size);
    take(base.devices,               ov.devices);
    take(base.spec_k,                ov.spec_k);
    take(base.max_batch_size,        ov.max_batch_size);
    take(base.max_seq_len,           ov.max_seq_len);
    take(base.kv_pool_tokens,        ov.kv_pool_tokens);
    take(base.prefill_chunk_size,    ov.prefill_chunk_size);
    take(base.prefix_cache_slots,    ov.prefix_cache_slots);
    take(base.cpu_offload_gib,       ov.cpu_offload_gib);
    take(base.burst_steps,           ov.burst_steps);
    take(base.http_workers,          ov.http_workers);
    take(base.enable_hipgraph,       ov.enable_hipgraph);
    take(base.enable_dual_stream,    ov.enable_dual_stream);
    take(base.enable_track_a_cumask, ov.enable_track_a_cumask);
    take(base.track_a_main_cus,      ov.track_a_main_cus);
    take(base.load_spec,             ov.load_spec);
    take(base.load_vision,           ov.load_vision);
    take(base.load_ple,              ov.load_ple);
    take(base.ple_on_host,           ov.ple_on_host);
    take(base.load_engram,           ov.load_engram);
    take(base.enable_hsaco,          ov.enable_hsaco);
    take(base.kv_quant,              ov.kv_quant);
    take(base.idx_fp8,               ov.idx_fp8);
    take(base.enable_short_bypass,   ov.enable_short_bypass);
    take(base.use_mxfp8_decode,      ov.use_mxfp8_decode);
    take(base.quant_lm_head_mxfp8,   ov.quant_lm_head_mxfp8);
    take(base.vision_max_size,       ov.vision_max_size);
    take(base.verbose,               ov.verbose);
    take(base.default_temperature,   ov.default_temperature);
    take(base.default_top_p,         ov.default_top_p);
    take(base.default_top_k,         ov.default_top_k);
    take(base.default_min_p,         ov.default_min_p);
    take(base.max_loras,             ov.max_loras);
    take(base.max_lora_rank,         ov.max_lora_rank);
    take(base.lora_dir,              ov.lora_dir);
    take(base.lora_merge_path,       ov.lora_merge_path);
    take(base.loras,                 ov.loras);
}

void adapt_preset_for_family(
    PresetConfig& preset,
    ModelFamily family,
    int visible_dev_count,
    size_t vram_bytes_per_gpu)
{
    if (!preset.is_adaptive_mode) return;
    const std::string nm = to_lower_ascii(preset.name);
    const int avail = std::max(1, visible_dev_count);
    const size_t vram_gib = (vram_bytes_per_gpu > 0)
        ? std::max<size_t>(1, vram_bytes_per_gpu / (1024ULL * 1024ULL * 1024ULL))
        : 64ULL;

    auto floor_pow2_cap = [](int n, int cap) -> int {
        const int lim = std::min(std::max(1, n), cap);
        if (lim >= 8) return 8;
        if (lim >= 4) return 4;
        if (lim >= 2) return 2;
        return 1;
    };

    if (nm == "speed") {
        if (!preset.pp_size) preset.pp_size = 1;
        if (family == ModelFamily::kNemoChonk) {
            if (!preset.tp_size) preset.tp_size = floor_pow2_cap(avail, 4);
            if (!preset.spec_k) preset.spec_k = 3;
        } else if (family == ModelFamily::kQwen4) {
            if (!preset.tp_size) preset.tp_size = floor_pow2_cap(avail, 2);
            if (!preset.spec_k) preset.spec_k = 3;
            if (!preset.ple_on_host) preset.ple_on_host = (vram_gib < 96ULL);
        } else if (family == ModelFamily::kDsv41) {
            if (!preset.tp_size) preset.tp_size = floor_pow2_cap(avail, 8);
            if (!preset.spec_k) preset.spec_k = 4;
            if (!preset.load_engram) preset.load_engram = true;
            if (!preset.enable_hsaco) preset.enable_hsaco = true;
        } else if (family == ModelFamily::kGeneric) {
            if (!preset.tp_size) preset.tp_size = floor_pow2_cap(avail, 2);
            if (!preset.spec_k) preset.spec_k = 0;
        }
    } else if (nm == "multiagent") {
        if (family == ModelFamily::kNemoChonk) {
            if (!preset.pp_size && !preset.tp_size) {
                if (vram_gib >= 128ULL) {
                    preset.pp_size = 1;
                    preset.tp_size = floor_pow2_cap(avail, 2);
                } else if (avail >= 4) {
                    preset.pp_size = 2;
                    preset.tp_size = 2;
                } else {
                    preset.pp_size = 1;
                    preset.tp_size = floor_pow2_cap(avail, 2);
                }
            }
            if (!preset.spec_k) preset.spec_k = 3;
        } else if (family == ModelFamily::kQwen4) {
            if (!preset.pp_size) preset.pp_size = 1;
            if (!preset.tp_size) preset.tp_size = (vram_gib >= 96ULL) ? 1 : floor_pow2_cap(avail, 2);
            if (!preset.spec_k) preset.spec_k = 3;
            if (!preset.ple_on_host) preset.ple_on_host = (vram_gib < 96ULL);
        } else if (family == ModelFamily::kDsv41) {
            if (!preset.pp_size && !preset.tp_size) {
                if (vram_gib >= 160ULL) {
                    preset.pp_size = 1;
                    preset.tp_size = floor_pow2_cap(avail, 8);
                } else if (avail >= 8) {
                    preset.pp_size = 4;
                    preset.tp_size = 2;
                } else if (avail >= 4) {
                    preset.pp_size = 2;
                    preset.tp_size = 2;
                } else {
                    preset.pp_size = 1;
                    preset.tp_size = floor_pow2_cap(avail, 2);
                }
            }
            if (!preset.spec_k) preset.spec_k = 4;
            if (!preset.load_engram) preset.load_engram = true;
        } else if (family == ModelFamily::kGeneric) {
            if (!preset.pp_size) preset.pp_size = 1;
            if (!preset.tp_size) preset.tp_size = floor_pow2_cap(avail, 2);
            if (!preset.spec_k) preset.spec_k = 0;
        }
    } else if (nm == "longctx") {
        if (family == ModelFamily::kQwen4) {
            if (!preset.ple_on_host) preset.ple_on_host = (vram_gib < 96ULL);
            if (!preset.spec_k) preset.spec_k = 3;
        } else if (family == ModelFamily::kNemoChonk) {
            if (!preset.spec_k) preset.spec_k = 3;
        } else if (family == ModelFamily::kDsv41) {
            if (!preset.spec_k) preset.spec_k = 4;
            if (!preset.load_engram) preset.load_engram = true;
        } else if (family == ModelFamily::kGeneric) {
            if (!preset.spec_k) preset.spec_k = 0;
        }
    }
}

bool parse_preset_json(
    std::string_view json_text,
    PresetConfig& out,
    std::string* err,
    const std::vector<std::string>& search_dirs)
{
    return parse_preset_json_impl(json_text, out, err, search_dirs, 0);
}

bool load_preset_file(
    const std::string& path,
    PresetConfig& out,
    std::string* err,
    const std::vector<std::string>& search_dirs)
{
    std::string content;
    if (!read_file_to_string(path, content)) {
        if (err) *err = "Failed to open profile file: " + path;
        return false;
    }
    if (!parse_preset_json_impl(content, out, err, search_dirs, 0)) return false;
    if (out.name.empty()) {
        const size_t sl = path.find_last_of("/\\");
        std::string stem = (sl == std::string::npos) ? path : path.substr(sl + 1);
        if (stem.size() > 5 && stem.compare(stem.size() - 5, 5, ".json") == 0) {
            stem.resize(stem.size() - 5);
        }
        out.name = std::move(stem);
    }
    if (out.category.empty()) out.category = "file";
    return true;
}

bool resolve_preset(
    const std::string& name,
    PresetConfig& out,
    std::string* err,
    const std::vector<std::string>& search_dirs)
{
    return resolve_preset_impl(name, out, err, search_dirs, 0);
}

std::vector<PresetConfig> list_all_presets(const std::vector<std::string>& search_dirs) {
    std::vector<PresetConfig> result = builtin_presets();
    std::unordered_map<std::string, size_t> index;
    for (size_t i = 0; i < result.size(); ++i) {
        index[to_lower_ascii(result[i].name)] = i;
    }

    const auto dirs = search_dirs.empty() ? default_profile_search_dirs(nullptr) : search_dirs;
    for (const auto& d : dirs) {
        std::error_code ec;
        if (!std::filesystem::exists(d, ec) || !std::filesystem::is_directory(d, ec)) continue;
        std::vector<std::string> files;
        for (const auto& ent : std::filesystem::directory_iterator(d, ec)) {
            if (ec) break;
            if (!ent.is_regular_file(ec)) continue;
            const std::string fn = ent.path().filename().string();
            if (fn.size() > 5 && fn.compare(fn.size() - 5, 5, ".json") == 0) {
                files.push_back(fn);
            }
        }
        std::sort(files.begin(), files.end());
        for (const auto& fn : files) {
            PresetConfig p;
            if (!load_preset_file(join_path(d, fn), p, nullptr, dirs)) continue;
            const std::string k = to_lower_ascii(p.name);
            auto it = index.find(k);
            if (it != index.end()) {
                result[it->second] = std::move(p);
            } else {
                index[k] = result.size();
                result.push_back(std::move(p));
            }
        }
    }
    return result;
}

std::string format_presets_table(const std::vector<PresetConfig>& presets) {
    std::ostringstream oss;
    oss << "Available sybila_core Presets (--preset <name> | --profile-file <path.json>):\n\n";
    oss << "  NAME                   TYPE   PPxTP/EP  PORT   MAX_SEQ   DESCRIPTION\n";
    oss << "  ---------------------  -----  --------  -----  --------  -------------------------------------------------\n";
    for (const auto& p : presets) {
        char row[256];
        std::string pxt = "auto";
        if (p.dp_size && *p.dp_size > 1) {
            pxt = "D" + std::to_string(*p.dp_size) + "x" + std::to_string(p.tp_size.value_or(1));
        } else if (p.pp_size && p.tp_size) {
            pxt = std::to_string(*p.pp_size) + "x" + std::to_string(*p.tp_size);
        } else if (p.pp_size) {
            pxt = std::to_string(*p.pp_size) + "x*";
        } else if (p.tp_size) {
            pxt = "*x" + std::to_string(*p.tp_size);
        }
        if (p.ep_size && *p.ep_size > 1) {
            pxt += "/E" + std::to_string(*p.ep_size);
        }
        std::string port_s = p.port ? std::to_string(*p.port) : "-";
        std::string seq_s = "-";
        if (p.max_seq_len) {
            if (*p.max_seq_len >= 1048576) seq_s = "1M";
            else if (*p.max_seq_len >= 1024) seq_s = std::to_string(*p.max_seq_len / 1024) + "K";
            else seq_s = std::to_string(*p.max_seq_len);
        }
        std::snprintf(row, sizeof(row), "  %-21s  %-5s  %-8s  %-5s  %-8s  ",
                      p.name.c_str(), p.category.c_str(), pxt.c_str(), port_s.c_str(), seq_s.c_str());
        oss << row << p.description << "\n";
    }
    oss << "\nPrecedence: Defaults -> --preset / --profile-file -> Explicit CLI flags (always win).\n";
    return oss.str();
}

} // namespace sybila
