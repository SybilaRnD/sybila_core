#pragma once

#include "runtime/mini_json.hpp"
#include "sybila/chat_tools.hpp"
#include "sybila/config.hpp"
#include "sybila/grammar.hpp"
#include "sybila/lora.hpp"
#include "sybila/presets.hpp"
#include "sybila/tokenizer.hpp"
#include "sybila/types.hpp"
#include "sybila/uds_shm.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sybila::server {

// ============================================================================
// HTTP & Concurrency Hard Limits (Audit Fixes Q3, Q4, Q8, Q11)
// ============================================================================
constexpr size_t  kMaxHeaderBytes      = 64ULL * 1024ULL;
constexpr size_t  kMaxBodyBytes        = 512ULL * 1024ULL * 1024ULL; // 512 MiB (images, video frames, 1M ctx via memfd zero-copy!)
constexpr int     kMaxTrailerLines     = 64;                         // cap chunked transfer trailers
constexpr size_t  kMaxQueuedConns      = 256;                        // bounded worker pool backlog
constexpr size_t  kMaxStopStrings      = 16;
constexpr size_t  kMaxLogitBiasEntries = 256;
constexpr int32_t kMaxTopLogprobs      = 20;
constexpr int32_t kMaxLegacyLogprobs   = 5;
constexpr int     kMaxBestOfN          = 8;
constexpr int     kMinPriority         = -100;
constexpr int     kMaxPriority         = 100;

// ============================================================================
// Unified Server CLI Options
// ============================================================================
struct ServerOpts {
    std::string preset_name;
    std::string profile_file;
    std::string model_dir;
    std::string opt_dir;
    std::string kernel_backend    = "auto";
    std::string served_model_name;
    std::string host              = "0.0.0.0";
    int         port              = 8001;
    std::string unix_socket;      // optional AF_UNIX domain socket path (0600, 0 TCP ports!)
    std::string api_key;

    int              tp_size            = 2;
    int              pp_size            = 1;
    int              dp_size            = 1;
    int              ep_size            = 1;
    std::vector<int> devices;
    int              spec_k             = -1;    // -1 = model default
    int              max_batch_size     = 16;
    int              max_seq_len        = 65536;
    int              kv_pool_tokens     = 0;
    int              prefill_chunk_size = 4096;
    int              prefix_cache_slots = 64;
    uint64_t         cpu_offload_bytes  = 0;
    int              burst_steps        = 16;
    int              http_workers       = 32;

    bool enable_hipgraph        = true;
    bool enable_dual_stream     = false; // zero-jitter MI250 HIPGraph default
    bool enable_track_a_cumask  = false;
    int  track_a_main_cus       = 96;
    bool enable_sliding_k       = false;
    bool enable_ngram_spec      = true;
    int  ngram_spec_k           = 5;
    bool adaptive_prefill_chunk = true;
    bool enable_grammar         = true;
    bool load_spec              = true;
    bool load_vision            = true;
    bool load_ple               = true;
    bool ple_on_host            = true;
    bool load_engram            = true;
    bool enable_hsaco           = true;
    bool kv_quant               = true;
    bool idx_fp8                = true;
    bool enable_short_bypass    = true;
    bool use_mxfp8_decode       = true;
    bool quant_lm_head_mxfp8    = false;
    bool verbose                = false;

    int vision_device_idx = 0; // rank index inside selected devices (default rank 0)
    int vision_max_size   = 0; // 0 = family default

    std::optional<float> default_temperature;
    std::optional<float> default_top_p;
    std::optional<int>   default_top_k;
    std::optional<float> default_min_p;

    // Dynamic Multi-LoRA & optional startup merge
    int         max_loras     = 8;
    int         max_lora_rank = 64;
    std::vector<std::pair<std::string, std::string>> loras;
    std::string lora_dir;
    std::string lora_merge_path;
};

struct HttpRequest {
    std::string method;
    std::string path;   // query-stripped path
    std::string target; // raw HTTP request target (path + optional ?query)
    std::unordered_map<std::string, std::string> headers;
    std::string body;
    sybila::ipc::ShmBuffer shm_body; // optional zero-copy read-only memfd from AF_UNIX SCM_RIGHTS

    std::string_view body_view() const noexcept {
        if (shm_body.valid()) return shm_body.view();
        return std::string_view(body);
    }
};

// ============================================================================
// Pure-C++ String, Auth, Device & Protocol Utilities (Unit-Tested 0% GPU!)
// ============================================================================

inline std::string to_lower_ascii(std::string_view s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

inline std::string trim_ws(std::string_view s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

inline std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = trim_ws(item);
        if (!item.empty()) out.push_back(std::atoi(item.c_str()));
    }
    return out;
}

inline std::string model_basename(const std::string& dir) {
    std::string s = dir;
    while (s.size() > 1 && (s.back() == '/' || s.back() == '\\')) s.pop_back();
    const size_t pos = s.find_last_of("/\\");
    return (pos == std::string::npos) ? s : s.substr(pos + 1);
}

// Constant-time string compare (resistant to timing side-channels on Bearer auth)
inline bool secure_equals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    }
    return diff == 0;
}

inline bool check_bearer_auth(
    const std::unordered_map<std::string, std::string>& headers,
    std::string_view expected_api_key) noexcept
{
    if (expected_api_key.empty()) return true;
    auto it = headers.find("authorization");
    if (it == headers.end() || it->second.size() <= 7) return false;
    static constexpr char kPrefix[7] = {'b','e','a','r','e','r',' '};
    for (size_t i = 0; i < 7; ++i) {
        if (std::tolower(static_cast<unsigned char>(it->second[i])) != kPrefix[i]) return false;
    }
    size_t b = 7;
    size_t e = it->second.size();
    while (b < e && std::isspace(static_cast<unsigned char>(it->second[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(it->second[e - 1]))) --e;
    return secure_equals(std::string_view(it->second.data() + b, e - b), expected_api_key);
}

// Accepts EITHER `Authorization: Bearer <key>` OR Anthropic `x-api-key: <key>` (both constant-time!)
inline bool check_server_auth(
    const std::unordered_map<std::string, std::string>& headers,
    std::string_view expected_api_key) noexcept
{
    if (expected_api_key.empty()) return true;
    const bool bearer_ok = check_bearer_auth(headers, expected_api_key);
    bool xkey_ok = false;
    if (auto it = headers.find("x-api-key"); it != headers.end()) {
        std::string_view val = it->second;
        size_t b = 0;
        size_t e = val.size();
        while (b < e && std::isspace(static_cast<unsigned char>(val[b]))) ++b;
        while (e > b && std::isspace(static_cast<unsigned char>(val[e - 1]))) --e;
        xkey_ok = secure_equals(val.substr(b, e - b), expected_api_key);
    }
    return bearer_ok || xkey_ok;
}

// Safe query parameter parser for `/admin/sleep?level=1` (rejects malformed %XX and CTL bytes!)
inline std::optional<std::string> parse_query_string_param(
    std::string_view target,
    std::string_view key)
{
    if (key.empty()) return std::nullopt;
    const size_t q = target.find('?');
    if (q == std::string_view::npos) return std::nullopt;
    const std::string_view qs = target.substr(q + 1);

    auto hex_nibble = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };

    size_t pos = 0;
    while (pos <= qs.size()) {
        const size_t amp = qs.find('&', pos);
        const std::string_view pair = (amp == std::string_view::npos)
            ? qs.substr(pos)
            : qs.substr(pos, amp - pos);
        if (!pair.empty()) {
            const size_t eq = pair.find('=');
            const std::string_view k = (eq == std::string_view::npos) ? pair : pair.substr(0, eq);
            if (k == key) {
                if (eq == std::string_view::npos) return std::string{};
                const std::string_view raw_v = pair.substr(eq + 1);
                std::string decoded;
                decoded.reserve(raw_v.size());
                for (size_t i = 0; i < raw_v.size(); ++i) {
                    unsigned char c = static_cast<unsigned char>(raw_v[i]);
                    if (c == '%' && i + 2 < raw_v.size()) {
                        const int hi = hex_nibble(raw_v[i + 1]);
                        const int lo = hex_nibble(raw_v[i + 2]);
                        if (hi < 0 || lo < 0) return std::nullopt;
                        c = static_cast<unsigned char>((hi << 4) | lo);
                        i += 2;
                    } else if (c == '%') {
                        return std::nullopt;
                    }
                    if (c < 0x20u || c == 0x7Fu) return std::nullopt;
                    decoded.push_back(static_cast<char>(c));
                }
                return decoded;
            }
        }
        if (amp == std::string_view::npos) break;
        pos = amp + 1;
    }
    return std::nullopt;
}

// Default GPU selection for total_ranks = pp_size * tp_size:
//   - Respects explicit `--devices` (or profile `devices`) when provided.
//   - Otherwise selects sequential logical GPUs 0..total_ranks-1 (respecting ROCR_VISIBLE_DEVICES).
inline bool select_safe_default_devices(
    int total_ranks,
    int visible_dev_count,
    const std::vector<int>& explicit_devices,
    std::array<int, kMaxTp>& out_devices,
    std::string* err = nullptr)
{
    if (total_ranks != 1 && total_ranks != 2 && total_ranks != 4 && total_ranks != 8) {
        if (err) *err = "Invalid total ranks (pp * tp must be 1, 2, 4, or 8)";
        return false;
    }
    if (!explicit_devices.empty()) {
        if (static_cast<int>(explicit_devices.size()) < total_ranks) {
            if (err) *err = "--devices count is smaller than pp * tp";
            return false;
        }
        for (int i = 0; i < total_ranks; ++i) {
            out_devices[static_cast<size_t>(i)] = explicit_devices[static_cast<size_t>(i)];
        }
        return true;
    }
    if (visible_dev_count > 0 && total_ranks > visible_dev_count) {
        if (err) *err = "Not enough visible GPUs (" + std::to_string(visible_dev_count) +
                        ") for pp * tp = " + std::to_string(total_ranks);
        return false;
    }
    for (int i = 0; i < total_ranks; ++i) {
        out_devices[static_cast<size_t>(i)] = i;
    }
    return true;
}

// ============================================================================
// Preset Application & Strict 3-Layer Server CLI Parser (Defaults -> Preset -> CLI!)
// ============================================================================

inline void apply_preset_to_server_opts(const PresetConfig& p, ServerOpts& o) {
    if (p.model_dir)             o.model_dir             = *p.model_dir;
    if (p.opt_dir)               o.opt_dir               = *p.opt_dir;
    if (p.kernel_backend)        o.kernel_backend        = *p.kernel_backend;
    if (p.served_model_name)     o.served_model_name     = *p.served_model_name;
    if (p.host)                  o.host                  = *p.host;
    if (p.port)                  o.port                  = *p.port;
    if (p.tp_size)               o.tp_size               = *p.tp_size;
    if (p.pp_size)               o.pp_size               = *p.pp_size;
    if (p.dp_size)               o.dp_size               = *p.dp_size;
    if (p.ep_size)               o.ep_size               = *p.ep_size;
    if (p.devices)               o.devices               = *p.devices;
    if (p.spec_k)                o.spec_k                = *p.spec_k;
    if (p.max_batch_size)        o.max_batch_size        = std::max(1, *p.max_batch_size);
    if (p.max_seq_len)           o.max_seq_len           = std::max(64, *p.max_seq_len);
    if (p.kv_pool_tokens)        o.kv_pool_tokens        = std::max(0, *p.kv_pool_tokens);
    if (p.prefill_chunk_size)    o.prefill_chunk_size    = std::max(64, *p.prefill_chunk_size);
    if (p.prefix_cache_slots)    o.prefix_cache_slots    = std::max(0, *p.prefix_cache_slots);
    if (p.cpu_offload_gib) {
        const double g = *p.cpu_offload_gib;
        if (std::isfinite(g) && g >= 0.0 && g <= 1048576.0) {
            o.cpu_offload_bytes = static_cast<uint64_t>(g * 1024.0 * 1024.0 * 1024.0);
        }
    }
    if (p.burst_steps)           o.burst_steps           = std::max(1, *p.burst_steps);
    if (p.http_workers)          o.http_workers          = std::max(2, std::min(256, *p.http_workers));
    if (p.enable_hipgraph)       o.enable_hipgraph       = *p.enable_hipgraph;
    if (p.enable_dual_stream)    o.enable_dual_stream    = *p.enable_dual_stream;
    if (p.enable_track_a_cumask) o.enable_track_a_cumask = *p.enable_track_a_cumask;
    if (p.track_a_main_cus)      o.track_a_main_cus      = *p.track_a_main_cus;
    if (p.load_spec)             o.load_spec             = *p.load_spec;
    if (p.load_vision)           o.load_vision           = *p.load_vision;
    if (p.load_ple)              o.load_ple              = *p.load_ple;
    if (p.ple_on_host)           o.ple_on_host           = *p.ple_on_host;
    if (p.load_engram)           o.load_engram           = *p.load_engram;
    if (p.enable_hsaco)          o.enable_hsaco          = *p.enable_hsaco;
    if (p.kv_quant)              o.kv_quant              = *p.kv_quant;
    if (p.idx_fp8)               o.idx_fp8               = *p.idx_fp8;
    if (p.enable_short_bypass)   o.enable_short_bypass   = *p.enable_short_bypass;
    if (p.use_mxfp8_decode)      o.use_mxfp8_decode      = *p.use_mxfp8_decode;
    if (p.quant_lm_head_mxfp8)   o.quant_lm_head_mxfp8   = *p.quant_lm_head_mxfp8;
    if (p.vision_max_size)       o.vision_max_size       = std::max(0, *p.vision_max_size);
    if (p.verbose)               o.verbose               = *p.verbose;
    if (p.default_temperature)   o.default_temperature   = *p.default_temperature;
    if (p.default_top_p)         o.default_top_p         = *p.default_top_p;
    if (p.default_top_k)         o.default_top_k         = *p.default_top_k;
    if (p.default_min_p)         o.default_min_p         = *p.default_min_p;
    if (p.max_loras)             o.max_loras             = std::clamp(*p.max_loras, 0, kMaxLoraSlots);
    if (p.max_lora_rank)         o.max_lora_rank         = std::clamp(*p.max_lora_rank, 1, 256);
    if (p.lora_dir)              o.lora_dir              = *p.lora_dir;
    if (p.lora_merge_path)       o.lora_merge_path       = *p.lora_merge_path;
    if (p.loras)                 o.loras                 = *p.loras;
}

// Resolves optional `"model": "base:adapter"` or bare `"model": "adapter"` against loaded LoRAs.
// Returns false ONLY when the client explicitly asks for `<served_model>:<unknown_adapter>`.
inline bool resolve_requested_lora(
    const json::JsonValue& root,
    std::string_view served_model_name,
    const std::function<bool(std::string_view)>& has_lora_fn,
    std::string& out_lora_name,
    std::string& out_response_model,
    std::string& out_err)
{
    out_lora_name.clear();
    out_response_model.assign(served_model_name);
    out_err.clear();

    const auto* jm = root.get("model");
    if (!jm || !jm->is_string() || jm->sval.empty()) {
        return true;
    }
    const std::string_view req_model = jm->sval;
    if (req_model == served_model_name || to_lower_ascii(req_model) == to_lower_ascii(served_model_name)) {
        return true;
    }

    std::string base, adapter;
    split_model_lora_spec(req_model, base, adapter);
    if (!adapter.empty()) {
        if (has_lora_fn && has_lora_fn(adapter)) {
            out_lora_name = adapter;
            out_response_model.assign(req_model);
            return true;
        }
        if (base == served_model_name || to_lower_ascii(base) == to_lower_ascii(served_model_name)) {
            out_err = "LoRA adapter '" + adapter + "' is not loaded on model '" +
                      std::string(served_model_name) +
                      "' (use POST /admin/lora/load or GET /admin/lora/list)";
            return false;
        }
    }
    if (has_lora_fn && has_lora_fn(req_model)) {
        out_lora_name.assign(req_model);
        out_response_model.assign(req_model);
        return true;
    }
    return true;
}

// ============================================================================
// Model-Family & generation_config.json Default Sampling Resolution
// Precedence: Family defaults -> <model_dir>/generation_config.json -> Preset -> CLI
// ============================================================================

inline SamplingParams family_default_sampling(ModelFamily family) noexcept {
    SamplingParams sp;
    switch (family) {
        case ModelFamily::kQwen4:
            sp.temperature = 1.0f;
            sp.top_p       = 0.95f;
            sp.top_k       = 20;
            sp.min_p       = 0.0f;
            break;
        case ModelFamily::kNemoChonk:
            sp.temperature = 1.0f;
            sp.top_p       = 1.0f;
            sp.top_k       = -1;
            sp.min_p       = 0.005f;
            break;
        case ModelFamily::kDsv41:
            sp.temperature = 1.0f;
            sp.top_p       = 0.95f;
            sp.top_k       = -1;
            sp.min_p       = 0.0f;
            break;
        default:
            sp.temperature = 1.0f;
            sp.top_p       = 1.0f;
            sp.top_k       = -1;
            sp.min_p       = 0.0f;
            break;
    }
    return sp;
}

inline SamplingParams resolve_default_sampling(
    ModelFamily family,
    const std::string& model_dir,
    const ServerOpts& opt,
    bool* out_from_gen_config = nullptr)
{
    if (out_from_gen_config) *out_from_gen_config = false;
    SamplingParams sp = family_default_sampling(family);

    // Layer 2: Auto-read <model_dir>/generation_config.json if present
    if (!model_dir.empty()) {
        std::string gpath = model_dir;
        if (!gpath.empty() && gpath.back() != '/' && gpath.back() != '\\') gpath += '/';
        gpath += "generation_config.json";
        std::ifstream ifs(gpath, std::ios::binary | std::ios::ate);
        if (ifs) {
            const std::streamsize sz = ifs.tellg();
            if (sz > 0 && sz <= 1024 * 1024) {
                std::string content(static_cast<size_t>(sz), '\0');
                ifs.seekg(0, std::ios::beg);
                if (ifs.read(content.data(), sz)) {
                    json::JsonValue root;
                    if (json::parse(content.data(), content.size(), root, nullptr) && root.is_object()) {
                        if (out_from_gen_config) *out_from_gen_config = true;
                        bool do_sample = true;
                        if (const auto* jds = root.get("do_sample"); jds && jds->is_bool()) {
                            do_sample = jds->bval;
                        }
                        if (!do_sample) {
                            sp.temperature = 0.0f;
                        } else {
                            if (const auto* j = root.get("temperature"); j && j->is_number()) {
                                const float v = j->as_float(sp.temperature);
                                if (std::isfinite(v) && v >= 0.0f) sp.temperature = v;
                            }
                            if (const auto* j = root.get("top_p"); j && j->is_number()) {
                                const float v = j->as_float(sp.top_p);
                                if (std::isfinite(v) && v > 0.0f && v <= 1.0f) sp.top_p = v;
                            }
                            if (const auto* j = root.get("top_k"); j && j->is_number()) {
                                sp.top_k = j->as_int(sp.top_k);
                            }
                            if (const auto* j = root.get("min_p"); j && j->is_number()) {
                                const float v = j->as_float(sp.min_p);
                                if (std::isfinite(v) && v >= 0.0f && v <= 1.0f) sp.min_p = v;
                            }
                            if (const auto* j = root.get("repetition_penalty"); j && j->is_number()) {
                                const float v = j->as_float(sp.repetition_penalty);
                                if (std::isfinite(v) && v > 0.0f) sp.repetition_penalty = v;
                            }
                        }
                    }
                }
            }
        }
    }

    // Layer 3: Preset / Explicit CLI overrides (always win!)
    if (opt.default_temperature) sp.temperature = *opt.default_temperature;
    if (opt.default_top_p)       sp.top_p       = *opt.default_top_p;
    if (opt.default_top_k)       sp.top_k       = *opt.default_top_k;
    if (opt.default_min_p)       sp.min_p       = *opt.default_min_p;
    return sp;
}

inline bool parse_server_args(
    int argc,
    char** argv,
    ServerOpts& o,
    bool& out_list_presets,
    bool& out_show_help,
    std::string* err = nullptr,
    int visible_dev_count = 1,
    const std::vector<std::string>& search_dirs_override = {},
    bool read_env_api_key = true,
    size_t vram_bytes_per_gpu = 0)
{
    out_list_presets = false;
    out_show_help    = false;

    if (read_env_api_key) {
        if (const char* env_key = std::getenv("SYBILA_API_KEY"); env_key && env_key[0] != '\0') {
            o.api_key = env_key;
        }
    }

    // Pass 1: Extract --help, --list-presets, --preset/--profile, --profile-file, and --model
    std::string preset_name;
    std::string profile_file;
    std::string cli_model_dir;
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        auto peek_next = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                if (err) *err = std::string("Missing value for ") + flag;
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { out_show_help = true; return true; }
        if (a == "--list-presets")      { out_list_presets = true; return true; }
        if (a == "--preset" || a == "--profile") {
            auto* v = peek_next(a.c_str()); if (!v) return false;
            preset_name = v;
        } else if (a == "--profile-file") {
            auto* v = peek_next("--profile-file"); if (!v) return false;
            profile_file = v;
        } else if (a == "--model" || a == "--model-dir") {
            auto* v = peek_next(a.c_str()); if (!v) return false;
            cli_model_dir = v;
        }
    }

    // Layer 2: Resolve & apply --preset and/or --profile-file
    const auto search_dirs = search_dirs_override.empty()
        ? default_profile_search_dirs(argc > 0 ? argv[0] : nullptr)
        : search_dirs_override;

    PresetConfig active_preset;
    bool has_preset = false;
    if (!preset_name.empty()) {
        if (!resolve_preset(preset_name, active_preset, err, search_dirs)) return false;
        has_preset = true;
    }
    if (!profile_file.empty()) {
        PresetConfig file_preset;
        if (!load_preset_file(profile_file, file_preset, err, search_dirs)) return false;
        if (has_preset) merge_preset_overlay(active_preset, file_preset);
        else active_preset = std::move(file_preset);
        has_preset = true;
    }
    if (has_preset) {
        const std::string probe_model = !cli_model_dir.empty()
            ? cli_model_dir
            : (active_preset.model_dir ? *active_preset.model_dir : std::string{});
        if (active_preset.is_adaptive_mode && !probe_model.empty()) {
            ModelManifest tmp_m;
            if (ModelManifest::detect_and_load(probe_model, tmp_m, nullptr)) {
                adapt_preset_for_family(active_preset, tmp_m.family, visible_dev_count, vram_bytes_per_gpu);
            }
        }
        apply_preset_to_server_opts(active_preset, o);
        o.preset_name  = !preset_name.empty() ? preset_name : active_preset.name;
        o.profile_file = profile_file;
    }

    // Layer 3: Replay ALL explicit CLI flags ON TOP of preset (explicit CLI always wins!)
    bool cli_devices_explicit = false;
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                if (err) *err = std::string("Missing value for ") + flag;
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "--preset" || a == "--profile" || a == "--profile-file") {
            if (!need(a.c_str())) return false; // already applied in Layer 2
        }
        else if (a == "--model" || a == "--model-dir") { auto* v = need(a.c_str()); if (!v) return false; o.model_dir = v; }
        else if (a == "--opt-dir") { auto* v = need("--opt-dir"); if (!v) return false; o.opt_dir = v; }
        else if (a == "--kernel-backend") { auto* v = need("--kernel-backend"); if (!v) return false; o.kernel_backend = v; }
        else if (a == "--served-model-name") { auto* v = need("--served-model-name"); if (!v) return false; o.served_model_name = v; }
        else if (a == "--host") { auto* v = need("--host"); if (!v) return false; o.host = v; }
        else if (a == "--port") { auto* v = need("--port"); if (!v) return false; o.port = std::atoi(v); }
        else if (a == "--unix-socket" || a == "--uds") {
            auto* v = need(a.c_str()); if (!v) return false;
            std::string p(v);
            if (p.rfind("unix://", 0) == 0) p = p.substr(7);
            else if (p.rfind("unix:", 0) == 0) p = p.substr(5);
            o.unix_socket = std::move(p);
        }
        else if (a == "--api-key") { auto* v = need("--api-key"); if (!v) return false; o.api_key = v; }
        else if (a == "--tp") { auto* v = need("--tp"); if (!v) return false; o.tp_size = std::atoi(v); }
        else if (a == "--pp") { auto* v = need("--pp"); if (!v) return false; o.pp_size = std::atoi(v); }
        else if (a == "--dp") { auto* v = need("--dp"); if (!v) return false; o.dp_size = std::atoi(v); }
        else if (a == "--ep") { auto* v = need("--ep"); if (!v) return false; o.ep_size = std::atoi(v); }
        else if (a == "--devices") { auto* v = need("--devices"); if (!v) return false; o.devices = parse_csv_ints(v); cli_devices_explicit = true; }
        else if (a == "--spec-k" || a == "--mtp-k") { auto* v = need(a.c_str()); if (!v) return false; o.spec_k = std::atoi(v); }
        else if (a == "--max-batch-size" || a == "--max-batch") { auto* v = need(a.c_str()); if (!v) return false; o.max_batch_size = std::max(1, std::atoi(v)); }
        else if (a == "--max-seq-len") { auto* v = need("--max-seq-len"); if (!v) return false; o.max_seq_len = std::max(64, std::atoi(v)); }
        else if (a == "--kv-pool-tokens") { auto* v = need("--kv-pool-tokens"); if (!v) return false; o.kv_pool_tokens = std::max(0, std::atoi(v)); }
        else if (a == "--prefill-chunk-size" || a == "--prefill-chunk") { auto* v = need(a.c_str()); if (!v) return false; o.prefill_chunk_size = std::max(64, std::atoi(v)); }
        else if (a == "--prefix-cache-slots") { auto* v = need("--prefix-cache-slots"); if (!v) return false; o.prefix_cache_slots = std::max(0, std::atoi(v)); }
        else if (a == "--cpu-offload-gib") {
            auto* v = need("--cpu-offload-gib"); if (!v) return false;
            char* ep = nullptr;
            const double g = std::strtod(v, &ep);
            if (ep == v || !std::isfinite(g) || g < 0.0 || g > 1048576.0) {
                if (err) *err = "--cpu-offload-gib must be finite and in [0, 1048576]";
                return false;
            }
            o.cpu_offload_bytes = static_cast<uint64_t>(g * 1024.0 * 1024.0 * 1024.0);
        }
        else if (a == "--burst") { auto* v = need("--burst"); if (!v) return false; o.burst_steps = std::max(1, std::atoi(v)); }
        else if (a == "--http-workers") { auto* v = need("--http-workers"); if (!v) return false; o.http_workers = std::max(2, std::min(256, std::atoi(v))); }
        else if (a == "--vision-max-size") { auto* v = need("--vision-max-size"); if (!v) return false; o.vision_max_size = std::max(0, std::atoi(v)); }
        else if (a == "--hipgraph") { o.enable_hipgraph = true; }
        else if (a == "--no-hipgraph") { o.enable_hipgraph = false; }
        else if (a == "--dual-stream") { o.enable_dual_stream = true; }
        else if (a == "--no-dual-stream") { o.enable_dual_stream = false; }
        else if (a == "--track-a-cumask") { o.enable_track_a_cumask = true; }
        else if (a == "--track-a-main-cus") { auto* v = need("--track-a-main-cus"); if (!v) return false; o.track_a_main_cus = std::atoi(v); }
        else if (a == "--sliding-k") { o.enable_sliding_k = true; }
        else if (a == "--no-sliding-k") { o.enable_sliding_k = false; }
        else if (a == "--ngram-spec") { o.enable_ngram_spec = true; }
        else if (a == "--no-ngram-spec") { o.enable_ngram_spec = false; }
        else if (a == "--ngram-k") {
            auto* v = need("--ngram-k"); if (!v) return false;
            char* ep = nullptr;
            const long nk = std::strtol(v, &ep, 10);
            if (ep == v || *ep != '\0' || nk < 0 || nk > kMaxSpecK) {
                if (err) *err = "--ngram-k must be an integer in [0, 10]";
                return false;
            }
            o.ngram_spec_k = static_cast<int>(nk);
        }
        else if (a == "--adaptive-chunk") { o.adaptive_prefill_chunk = true; }
        else if (a == "--no-adaptive-chunk") { o.adaptive_prefill_chunk = false; }
        else if (a == "--grammar") { o.enable_grammar = true; }
        else if (a == "--no-grammar") { o.enable_grammar = false; }
        else if (a == "--no-spec" || a == "--no-mtp") { o.load_spec = false; o.spec_k = 0; }
        else if (a == "--no-vision") { o.load_vision = false; }
        else if (a == "--vision") { o.load_vision = true; }
        else if (a == "--kv-bf16") { o.kv_quant = false; }
        else if (a == "--kv-quant" || a == "--kv-nvfp4" || a == "--kv-fp8") { o.kv_quant = true; }
        else if (a == "--idx-bf16") { o.idx_fp8 = false; }
        else if (a == "--no-short-bypass" || a == "--no-dsa-bypass" || a == "--no-qsa-bypass") { o.enable_short_bypass = false; }
        else if (a == "--no-mxfp8-decode") { o.use_mxfp8_decode = false; }
        else if (a == "--quant-lm-head-mxfp8") { o.quant_lm_head_mxfp8 = true; }
        else if (a == "--no-quant-lm-head-mxfp8") { o.quant_lm_head_mxfp8 = false; }
        else if (a == "--quant-lm-head") {
            auto* v = need("--quant-lm-head"); if (!v) return false;
            const std::string ql = to_lower_ascii(v);
            if (ql == "mxfp8") o.quant_lm_head_mxfp8 = true;
            else if (ql == "bf16") o.quant_lm_head_mxfp8 = false;
            else {
                if (err) *err = "--quant-lm-head must be 'mxfp8' or 'bf16'";
                return false;
            }
        }
        else if (a == "--no-ple") { o.load_ple = false; }
        else if (a == "--no-ple-host") { o.ple_on_host = false; }
        else if (a == "--ple-host") { o.ple_on_host = true; }
        else if (a == "--no-engram") { o.load_engram = false; }
        else if (a == "--no-hsaco") { o.enable_hsaco = false; }
        else if (a == "--verbose") { o.verbose = true; }
        else if (a == "--default-temperature") {
            auto* v = need("--default-temperature"); if (!v) return false;
            const float f = std::strtof(v, nullptr);
            if (!std::isfinite(f) || f < 0.0f) { if (err) *err = "--default-temperature must be finite and >= 0"; return false; }
            o.default_temperature = f;
        }
        else if (a == "--default-top-p") {
            auto* v = need("--default-top-p"); if (!v) return false;
            const float f = std::strtof(v, nullptr);
            if (!std::isfinite(f) || f <= 0.0f || f > 1.0f) { if (err) *err = "--default-top-p must be in (0, 1]"; return false; }
            o.default_top_p = f;
        }
        else if (a == "--default-top-k") {
            auto* v = need("--default-top-k"); if (!v) return false;
            o.default_top_k = std::atoi(v);
        }
        else if (a == "--default-min-p") {
            auto* v = need("--default-min-p"); if (!v) return false;
            const float f = std::strtof(v, nullptr);
            if (!std::isfinite(f) || f < 0.0f || f > 1.0f) { if (err) *err = "--default-min-p must be in [0, 1]"; return false; }
            o.default_min_p = f;
        }
        else if (a == "--lora") {
            auto* v = need("--lora"); if (!v) return false;
            std::string ln, lp;
            if (!parse_lora_cli_spec(v, ln, lp, err)) return false;
            o.loras.emplace_back(std::move(ln), std::move(lp));
        }
        else if (a == "--lora-dir") {
            auto* v = need("--lora-dir"); if (!v) return false;
            o.lora_dir = v;
        }
        else if (a == "--lora-merge") {
            auto* v = need("--lora-merge"); if (!v) return false;
            o.lora_merge_path = v;
        }
        else if (a == "--max-loras") {
            auto* v = need("--max-loras"); if (!v) return false;
            o.max_loras = std::clamp(std::atoi(v), 0, kMaxLoraSlots);
        }
        else if (a == "--max-lora-rank") {
            auto* v = need("--max-lora-rank"); if (!v) return false;
            o.max_lora_rank = std::clamp(std::atoi(v), 1, 256);
        }
        else {
            if (err) *err = "Unknown option: " + a;
            return false;
        }
    }

    if (o.model_dir.empty()) {
        if (err) *err = "--model <dir> (or a rack --preset <name>) is required";
        return false;
    }
    if (o.unix_socket.empty() && (o.port <= 0 || o.port > 65535)) {
        if (err) *err = "Invalid --port (must be 1..65535)";
        return false;
    }
    if (!o.unix_socket.empty() && o.unix_socket.size() >= 108) {
        if (err) *err = "--unix-socket path too long (max 107 bytes for AF_UNIX sockaddr_un)";
        return false;
    }
    if (!validate_parallel_topology(o.dp_size, o.tp_size, o.ep_size, o.pp_size, err, /*cli_names=*/true)) {
        return false;
    }
    if (o.ngram_spec_k < 0 || o.ngram_spec_k > kMaxSpecK) {
        if (err) *err = "--ngram-k must be in [0, 10]";
        return false;
    }
    const int total_ranks = (o.dp_size > 1) ? (o.dp_size * o.tp_size) : (o.pp_size * o.tp_size);
    // When launched under ROCR_VISIBLE_DEVICES (e.g. ROCR_VISIBLE_DEVICES=6 --preset qwen4-gpu6),
    // physical GPU IDs from a rack preset may exceed visible_dev_count; remap to logical 0..total_ranks-1.
    if (!cli_devices_explicit && !o.devices.empty() && visible_dev_count > 0 && visible_dev_count >= total_ranks) {
        bool out_of_range = false;
        for (int d : o.devices) {
            if (d < 0 || d >= visible_dev_count) { out_of_range = true; break; }
        }
        if (out_of_range) {
            o.devices.resize(static_cast<size_t>(total_ranks));
            for (int r = 0; r < total_ranks; ++r) o.devices[static_cast<size_t>(r)] = r;
        }
    }
    if (o.served_model_name.empty()) {
        o.served_model_name = model_basename(o.model_dir);
    }
    if (!o.load_spec) o.spec_k = 0;
    return true;
}

// ============================================================================
// Non-Blocking Token Queue for SSE Streaming (Audit Fix Q4!)
// GPU Scheduler thread ONLY pushes token IDs (~50 ns) and NEVER touches socket fd!
// ============================================================================
class SseTokenQueue {
public:
    bool push(int32_t tid) {
        if (cancelled_.load(std::memory_order_acquire)) return false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            tokens_.push_back(tid);
        }
        cv_.notify_one();
        return true;
    }

    void mark_done() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            finished_ = true;
        }
        cv_.notify_one();
    }

    void cancel() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            cancelled_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
    }

    bool is_cancelled() const noexcept {
        return cancelled_.load(std::memory_order_acquire);
    }

    bool pop_batch(std::vector<int32_t>& out) {
        out.clear();
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() { return !tokens_.empty() || finished_ || cancelled_.load(std::memory_order_acquire); });
        while (!tokens_.empty()) {
            out.push_back(tokens_.front());
            tokens_.pop_front();
        }
        return !out.empty() || (!finished_ && !cancelled_.load(std::memory_order_acquire));
    }

private:
    std::mutex              mu_;
    std::condition_variable cv_;
    std::deque<int32_t>     tokens_;
    bool                    finished_ = false;
    std::atomic<bool>       cancelled_{false};
};

// Multi-branch + Logprobs-aware Non-Blocking SSE Event Queue (supports Best-of-N & logprobs!)
struct SseTokenEvent {
    int              branch_idx = 0;
    int32_t          token_id   = -1;
    bool             has_lp     = false;
    TokenLogprobInfo lp;
};

class SseEventQueue {
public:
    bool push(int branch_idx, int32_t tid, const TokenLogprobInfo* lp = nullptr) {
        if (cancelled_.load(std::memory_order_acquire)) return false;
        if (branch_idx >= 0 && branch_idx < 32) {
            const uint32_t bit = 1u << static_cast<unsigned>(branch_idx);
            if ((cancelled_branches_.load(std::memory_order_acquire) & bit) != 0u) return false;
        }
        SseTokenEvent ev;
        ev.branch_idx = branch_idx;
        ev.token_id   = tid;
        if (lp) {
            ev.has_lp = true;
            ev.lp     = *lp;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            events_.push_back(std::move(ev));
        }
        cv_.notify_one();
        return true;
    }

    void mark_done() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            finished_ = true;
        }
        cv_.notify_one();
    }

    void cancel() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            cancelled_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
    }

    void cancel_branch(int branch_idx) {
        if (branch_idx >= 0 && branch_idx < 32) {
            cancelled_branches_.fetch_or(1u << static_cast<unsigned>(branch_idx), std::memory_order_release);
        }
    }

    bool is_cancelled() const noexcept {
        return cancelled_.load(std::memory_order_acquire);
    }

    bool pop_batch(std::vector<SseTokenEvent>& out) {
        out.clear();
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() { return !events_.empty() || finished_ || cancelled_.load(std::memory_order_acquire); });
        while (!events_.empty()) {
            out.push_back(std::move(events_.front()));
            events_.pop_front();
        }
        return !out.empty() || (!finished_ && !cancelled_.load(std::memory_order_acquire));
    }

private:
    std::mutex                mu_;
    std::condition_variable   cv_;
    std::deque<SseTokenEvent> events_;
    bool                      finished_ = false;
    std::atomic<bool>         cancelled_{false};
    std::atomic<uint32_t>     cancelled_branches_{0u};
};

// ============================================================================
// Strict OpenAI Request Validators (Audit Fixes Q8 & Q11)
// ============================================================================

inline bool parse_sampling_params(
    const json::JsonValue& root,
    SamplingParams& sp,
    std::string& err,
    int vocab_size = 0)
{
    if (const auto* j = root.get("temperature"); j && !j->is_null()) {
        if (!j->is_number()) { err = "temperature must be a number"; return false; }
        sp.temperature = j->as_float(0.0f);
        if (!std::isfinite(sp.temperature) || sp.temperature < 0.0f) {
            err = "temperature must be finite and >= 0";
            return false;
        }
    }
    if (const auto* j = root.get("top_p"); j && !j->is_null()) {
        if (!j->is_number()) { err = "top_p must be a number"; return false; }
        sp.top_p = j->as_float(1.0f);
        if (!std::isfinite(sp.top_p) || sp.top_p <= 0.0f || sp.top_p > 1.0f) {
            err = "top_p must be in (0, 1]";
            return false;
        }
    }
    if (const auto* j = root.get("top_k"); j && !j->is_null()) {
        if (!j->is_number()) { err = "top_k must be an integer"; return false; }
        sp.top_k = j->as_int(-1);
    }
    if (const auto* j = root.get("min_p"); j && !j->is_null()) {
        if (!j->is_number()) { err = "min_p must be a number"; return false; }
        sp.min_p = j->as_float(0.0f);
        if (!std::isfinite(sp.min_p) || sp.min_p < 0.0f || sp.min_p > 1.0f) {
            err = "min_p must be in [0, 1]";
            return false;
        }
    }
    if (const auto* j = root.get("repetition_penalty"); j && !j->is_null()) {
        if (!j->is_number()) { err = "repetition_penalty must be a number"; return false; }
        sp.repetition_penalty = j->as_float(1.0f);
        if (!std::isfinite(sp.repetition_penalty) || sp.repetition_penalty <= 0.0f) {
            err = "repetition_penalty must be > 0";
            return false;
        }
    }
    if (const auto* j = root.get("presence_penalty"); j && !j->is_null()) {
        if (!j->is_number()) { err = "presence_penalty must be a number"; return false; }
        sp.presence_penalty = j->as_float(0.0f);
        if (!std::isfinite(sp.presence_penalty) || sp.presence_penalty < -2.0f || sp.presence_penalty > 2.0f) {
            err = "presence_penalty must be in [-2, 2]";
            return false;
        }
    }
    if (const auto* j = root.get("frequency_penalty"); j && !j->is_null()) {
        if (!j->is_number()) { err = "frequency_penalty must be a number"; return false; }
        sp.frequency_penalty = j->as_float(0.0f);
        if (!std::isfinite(sp.frequency_penalty) || sp.frequency_penalty < -2.0f || sp.frequency_penalty > 2.0f) {
            err = "frequency_penalty must be in [-2, 2]";
            return false;
        }
    }
    if (const auto* j = root.get("seed"); j && !j->is_null()) {
        if (!j->is_number()) { err = "seed must be an integer"; return false; }
        sp.has_seed = true;
        sp.seed = j->as_u64(0ULL);
    }
    if (const auto* j = root.get("ignore_eos"); j && !j->is_null()) {
        if (!j->is_bool()) { err = "ignore_eos must be a boolean"; return false; }
        sp.ignore_eos = j->bval;
    }
    if (const auto* j = root.get("stop_token_ids"); j && !j->is_null()) {
        if (!j->is_array()) { err = "stop_token_ids must be an array of integers"; return false; }
        sp.stop_token_ids.clear();
        for (const auto& item : j->aval) {
            if (!item.is_int() || item.is_u64_overflow || item.ival < 0 ||
                (vocab_size > 0 && item.ival >= vocab_size)) {
                err = "stop_token_ids entries must be integers in [0, vocab_size)";
                return false;
            }
            sp.stop_token_ids.push_back(static_cast<int32_t>(item.ival));
        }
    }
    if (const auto* j = root.get("logit_bias"); j && !j->is_null()) {
        if (!j->is_object()) { err = "logit_bias must be a JSON object mapping token_id string to bias"; return false; }
        if (j->oval.size() > kMaxLogitBiasEntries) {
            err = "logit_bias exceeds maximum 256 entries";
            return false;
        }
        sp.logit_bias.clear();
        sp.logit_bias.reserve(j->oval.size());
        for (const auto& [k, v] : j->oval) {
            if (k.empty() || k.size() > 10) {
                err = "logit_bias key '" + k + "' must be a non-negative integer token ID";
                return false;
            }
            int64_t tid = 0;
            for (unsigned char c : k) {
                if (c < '0' || c > '9') {
                    err = "logit_bias key '" + k + "' must be a non-negative integer token ID";
                    return false;
                }
                tid = tid * 10 + static_cast<int64_t>(c - '0');
                if (tid > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
                    err = "logit_bias token ID overflow";
                    return false;
                }
            }
            if (vocab_size > 0 && tid >= static_cast<int64_t>(vocab_size)) {
                err = "logit_bias token ID " + k + " out of bounds [0, " + std::to_string(vocab_size) + ")";
                return false;
            }
            if (!v.is_number()) {
                err = "logit_bias value for token '" + k + "' must be a number in [-100, 100]";
                return false;
            }
            const double dv = v.as_double(std::numeric_limits<double>::quiet_NaN());
            if (!std::isfinite(dv) || dv < -100.0 || dv > 100.0) {
                err = "logit_bias value for token '" + k + "' must be finite and in [-100, 100]";
                return false;
            }
            sp.logit_bias.emplace_back(static_cast<int32_t>(tid), static_cast<float>(dv));
        }
        std::sort(sp.logit_bias.begin(), sp.logit_bias.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    if (const auto* j = root.get("logprobs"); j && !j->is_null()) {
        if (j->is_bool()) {
            sp.logprobs = j->bval;
        } else if (j->is_int() && !j->is_u64_overflow) {
            if (j->ival < 0 || j->ival > kMaxLegacyLogprobs) {
                err = "logprobs integer must be in [0, 5]";
                return false;
            }
            sp.logprobs     = (j->ival > 0);
            sp.top_logprobs = static_cast<int32_t>(j->ival);
        } else {
            err = "logprobs must be a boolean or integer in [0, 5]";
            return false;
        }
    }
    if (const auto* j = root.get("top_logprobs"); j && !j->is_null()) {
        if (!j->is_int() || j->is_u64_overflow || j->ival < 0 || j->ival > kMaxTopLogprobs) {
            err = "top_logprobs must be an integer in [0, 20]";
            return false;
        }
        sp.top_logprobs = static_cast<int32_t>(j->ival);
        if (sp.top_logprobs > 0) sp.logprobs = true;
    }
    if (const auto* j = root.get("prompt_logprobs"); j && !j->is_null()) {
        if (!j->is_bool()) { err = "prompt_logprobs must be a boolean"; return false; }
        sp.prompt_logprobs = j->bval;
    }
    if (const auto* j = root.get("echo_logprobs"); j && !j->is_null()) {
        if (!j->is_bool()) { err = "echo_logprobs must be a boolean"; return false; }
        sp.prompt_logprobs = sp.prompt_logprobs || j->bval;
    }
    return true;
}

inline bool parse_request_n(const json::JsonValue& root, int& out_n, std::string& err) {
    out_n = 1;
    const auto* j = root.get("n");
    if (!j || j->is_null()) return true;
    if (!j->is_int() || j->is_u64_overflow || j->ival < 1 || j->ival > kMaxBestOfN) {
        err = "'n' must be an integer in [1, 8]";
        return false;
    }
    out_n = static_cast<int>(j->ival);
    return true;
}

inline bool parse_request_priority(const json::JsonValue& root, int& out_priority, std::string& err) {
    out_priority = 0;
    const auto* j = root.get("priority");
    if (!j || j->is_null()) return true;
    if (!j->is_int() || j->is_u64_overflow) {
        err = "'priority' must be an integer";
        return false;
    }
    out_priority = static_cast<int>(
        std::clamp<int64_t>(j->ival, static_cast<int64_t>(kMinPriority), static_cast<int64_t>(kMaxPriority)));
    return true;
}

inline bool parse_stop_strings(
    const json::JsonValue& root,
    std::vector<std::string>& out,
    std::string& err)
{
    out.clear();
    const auto* js = root.get("stop");
    if (!js || js->is_null()) return true;
    if (js->is_string()) {
        if (!js->sval.empty()) out.push_back(js->sval);
        return true;
    }
    if (js->is_array()) {
        if (js->aval.size() > kMaxStopStrings) {
            err = "At most 16 stop strings are allowed";
            return false;
        }
        for (const auto& v : js->aval) {
            if (!v.is_string()) { err = "'stop' array elements must be strings"; return false; }
            if (!v.sval.empty()) out.push_back(v.sval);
        }
        return true;
    }
    err = "'stop' must be a string or array of strings";
    return false;
}

// Strict token-ID array validator for `/v1/completions` (Audit Fix Q8!)
inline bool validate_completion_token_ids(
    const json::JsonValue& arr,
    int vocab_size,
    std::vector<int32_t>& out_ids,
    std::string& err)
{
    out_ids.clear();
    if (!arr.is_array() || arr.aval.empty()) {
        err = "'prompt' token-ID array must be non-empty";
        return false;
    }
    if (vocab_size <= 0) {
        err = "Invalid model vocab_size";
        return false;
    }
    out_ids.reserve(arr.aval.size());
    for (size_t i = 0; i < arr.aval.size(); ++i) {
        const auto& v = arr.aval[i];
        if (!v.is_int() || v.is_u64_overflow || v.ival < 0 || v.ival >= static_cast<int64_t>(vocab_size)) {
            err = "'prompt' token-ID at index " + std::to_string(i) +
                  " out of bounds [0, " + std::to_string(vocab_size) + ")";
            out_ids.clear();
            return false;
        }
        out_ids.push_back(static_cast<int32_t>(v.ival));
    }
    return true;
}

inline bool parse_chat_render_options(
    const json::JsonValue& root,
    ModelFamily family,
    proto::ChatRenderOptions& opts,
    std::string& err)
{
    opts = proto::ChatRenderOptions{};
    opts.default_thinking = (family == ModelFamily::kDsv41 || family == ModelFamily::kQwen4);

    if (const auto* j = root.get("tools"); j && !j->is_null()) {
        if (!j->is_array()) { err = "'tools' must be an array"; return false; }
        opts.tools = j;
    }
    if (const auto* j = root.get("tool_choice"); j && !j->is_null()) {
        opts.tool_choice = j;
    }
    if (const auto* j = root.get("response_format"); j && !j->is_null()) {
        if (!j->is_object()) { err = "'response_format' must be an object"; return false; }
        opts.response_format = j;
    }
    if (const auto* je = root.get("reasoning_effort"); je && !je->is_null()) {
        if (je->is_string()) opts.reasoning_effort = je->sval;
        else if (je->is_int()) opts.reasoning_effort = std::to_string(je->ival);
        else { err = "'reasoning_effort' must be a string or integer"; return false; }
    } else if (const auto* jr = root.get("reasoning"); jr && jr->is_object()) {
        if (const auto* jre = jr->get("effort"); jre && !jre->is_null()) {
            if (jre->is_string()) opts.reasoning_effort = jre->sval;
            else if (jre->is_int()) opts.reasoning_effort = std::to_string(jre->ival);
        }
    }

    auto read_bool_opt = [&](const json::JsonValue* obj, const char* key, bool& dst, bool* seen = nullptr) -> bool {
        if (!obj || !obj->is_object()) return true;
        if (const auto* v = obj->get(key); v && !v->is_null()) {
            if (!v->is_bool()) { err = std::string("'") + key + "' must be a boolean"; return false; }
            dst = v->bval;
            if (seen) *seen = true;
        }
        return true;
    };

    const json::JsonValue* ctk = root.get("chat_template_kwargs");
    if (ctk && !ctk->is_null() && !ctk->is_object()) {
        err = "'chat_template_kwargs' must be an object";
        return false;
    }

    if (!read_bool_opt(&root, "enable_thinking", opts.enable_thinking, &opts.has_enable_thinking)) return false;
    if (!read_bool_opt(&root, "thinking",        opts.enable_thinking, &opts.has_enable_thinking)) return false;
    if (!read_bool_opt(ctk,   "enable_thinking", opts.enable_thinking, &opts.has_enable_thinking)) return false;
    if (!read_bool_opt(ctk,   "thinking",        opts.enable_thinking, &opts.has_enable_thinking)) return false;

    auto read_thinking_mode = [&](const json::JsonValue* obj) -> bool {
        if (!obj || !obj->is_object()) return true;
        if (const auto* tm = obj->get("thinking_mode"); tm && !tm->is_null()) {
            if (!tm->is_string()) { err = "'thinking_mode' must be a string"; return false; }
            if (tm->sval == "thinking") {
                opts.enable_thinking = true;
                opts.has_enable_thinking = true;
            } else if (tm->sval == "chat") {
                opts.enable_thinking = false;
                opts.has_enable_thinking = true;
            } else {
                err = "'thinking_mode' must be \"thinking\" or \"chat\"";
                return false;
            }
        }
        return true;
    };
    if (!read_thinking_mode(&root)) return false;
    if (!read_thinking_mode(ctk))   return false;

    if (opts.reasoning_effort.empty() && ctk && ctk->is_object()) {
        if (const auto* je = ctk->get("reasoning_effort"); je && !je->is_null()) {
            if (je->is_string()) opts.reasoning_effort = je->sval;
            else if (je->is_int()) opts.reasoning_effort = std::to_string(je->ival);
            else { err = "'chat_template_kwargs.reasoning_effort' must be a string or integer"; return false; }
        }
    }
    if (!read_bool_opt(&root, "preserve_thinking", opts.preserve_thinking)) return false;
    if (!read_bool_opt(ctk,   "preserve_thinking", opts.preserve_thinking)) return false;
    if (!read_bool_opt(&root, "drop_thinking", opts.drop_thinking)) return false;
    if (!read_bool_opt(ctk,   "drop_thinking", opts.drop_thinking)) return false;
    if (!read_bool_opt(&root, "add_generation_prompt", opts.add_generation_prompt)) return false;
    if (!read_bool_opt(ctk,   "add_generation_prompt", opts.add_generation_prompt)) return false;
    if (!read_bool_opt(&root, "continue_final_message", opts.continue_final_message)) return false;
    if (!read_bool_opt(ctk,   "continue_final_message", opts.continue_final_message)) return false;

    const json::JsonValue* jtb = root.get("thinking_budget");
    if ((!jtb || jtb->is_null()) && ctk && ctk->is_object()) jtb = ctk->get("thinking_budget");
    if (jtb && !jtb->is_null()) {
        if (!jtb->is_int() || jtb->is_u64_overflow || jtb->ival < 0) {
            err = "'thinking_budget' must be a non-negative integer";
            return false;
        }
        opts.thinking_budget = static_cast<int32_t>(std::min<int64_t>(jtb->ival, 1000000));
    }
    return true;
}

// ============================================================================
// Constrained Decoding GrammarSpec Builder (JSON Object, JSON Schema, Regex, Forced Tool)
// ============================================================================

inline bool build_grammar_spec_from_request(
    const json::JsonValue& root,
    ModelFamily family,
    const proto::ChatRenderOptions& ropts,
    grammar::GrammarSpec& out,
    std::string& err)
{
    out = grammar::GrammarSpec{};
    err.clear();

    const json::JsonValue* jregex = root.get("guided_regex");
    const bool has_regex = (jregex && !jregex->is_null());
    if (has_regex && !jregex->is_string()) {
        err = "'guided_regex' must be a string";
        return false;
    }

    const json::JsonValue* rf = ropts.response_format ? ropts.response_format : root.get("response_format");
    bool has_rf_constraint = false;
    if (rf && !rf->is_null()) {
        if (!rf->is_object()) {
            err = "'response_format' must be a JSON object";
            return false;
        }
        const auto* jtype = rf->get("type");
        if (!jtype || !jtype->is_string()) {
            err = "'response_format.type' must be a string";
            return false;
        }
        if (jtype->sval == "json_object" || jtype->sval == "json_schema") {
            has_rf_constraint = true;
        } else if (jtype->sval != "text") {
            err = "Unsupported response_format.type: '" + jtype->sval + "'";
            return false;
        }
    }

    if (has_regex && has_rf_constraint) {
        err = "Cannot specify both 'guided_regex' and a structured 'response_format'";
        return false;
    }

    // 1. guided_regex
    if (has_regex) {
        out.kind          = grammar::GrammarKind::kRegex;
        out.regex_pattern = jregex->sval;
        return true;
    }

    // 2. response_format (json_object / json_schema)
    if (has_rf_constraint) {
        const std::string& rftype = rf->get("type")->sval;
        if (rftype == "json_object") {
            out.kind             = grammar::GrammarKind::kJsonObject;
            out.allow_whitespace = true;
            return true;
        }
        const json::JsonValue* js_wrap = rf->get("json_schema");
        if (!js_wrap || !js_wrap->is_object()) {
            err = "'response_format' with type=\"json_schema\" requires object 'json_schema'";
            return false;
        }
        const json::JsonValue* jschema = js_wrap->get("schema");
        if (!jschema || !jschema->is_object()) {
            err = "'response_format.json_schema' requires object 'schema'";
            return false;
        }
        out.kind             = grammar::GrammarKind::kJsonSchema;
        out.schema_json      = proto::serialize_json_value(*jschema, /*python_spaces=*/false);
        out.allow_whitespace = true;
        return true;
    }

    // 3. Forced tool_choice ("required" or specific function object)
    const json::JsonValue* tc    = ropts.tool_choice ? ropts.tool_choice : root.get("tool_choice");
    const json::JsonValue* tools = ropts.tools       ? ropts.tools       : root.get("tools");
    if (!tc || tc->is_null()) return true;

    bool force_required = false;
    std::string forced_fn;
    if (tc->is_string()) {
        if (tc->sval == "required") {
            force_required = true;
        } else if (tc->sval == "auto" || tc->sval == "none") {
            return true;
        } else {
            err = "Unsupported tool_choice: '" + tc->sval + "'";
            return false;
        }
    } else if (tc->is_object()) {
        const auto* jt = tc->get("type");
        if (jt && jt->is_string() && jt->sval == "function") {
            if (const auto* jfn = tc->get("function"); jfn && jfn->is_object()) {
                if (const auto* jn = jfn->get("name"); jn && jn->is_string()) forced_fn = jn->sval;
            } else if (const auto* jn = tc->get("name"); jn && jn->is_string()) {
                forced_fn = jn->sval;
            }
            if (forced_fn.empty()) {
                err = "Forced tool_choice object missing non-empty function 'name'";
                return false;
            }
        } else if (jt && jt->is_string() && (jt->sval == "auto" || jt->sval == "none")) {
            return true;
        } else if (jt && jt->is_string() && jt->sval == "any") {
            force_required = true;
        } else {
            err = "Unsupported tool_choice object";
            return false;
        }
    } else {
        err = "'tool_choice' must be a string or object";
        return false;
    }

    if (!force_required && forced_fn.empty()) return true;

    if (!tools || !tools->is_array() || tools->aval.empty()) {
        err = "Forced tool_choice requires a non-empty 'tools' array";
        return false;
    }

    std::vector<grammar::ToolSchemaSpec> allowed;
    allowed.reserve(tools->aval.size());
    std::string forced_schema;
    bool found_forced = false;

    for (const auto& item : tools->aval) {
        if (!item.is_object()) {
            err = "'tools' array elements must be objects";
            return false;
        }
        const json::JsonValue* fn = item.get("function") ? item.get("function") : &item;
        if (!fn || !fn->is_object()) {
            err = "Tool entry missing 'function' object";
            return false;
        }
        const auto* jn = fn->get("name");
        if (!jn || !jn->is_string() || jn->sval.empty()) {
            err = "Tool entry missing non-empty 'name'";
            return false;
        }
        std::string schema_str;
        if (const auto* jp = fn->get("parameters"); jp && jp->is_object()) {
            schema_str = proto::serialize_json_value(*jp, /*python_spaces=*/false);
        }
        if (!forced_fn.empty() && jn->sval == forced_fn) {
            found_forced  = true;
            forced_schema = schema_str;
        }
        allowed.push_back(grammar::ToolSchemaSpec{jn->sval, std::move(schema_str)});
    }

    if (!forced_fn.empty() && !found_forced) {
        err = "Forced tool_choice function '" + forced_fn + "' not found in 'tools'";
        return false;
    }

    out.kind             = grammar::GrammarKind::kToolCall;
    out.allow_whitespace = true;
    out.allowed_tools    = std::move(allowed);
    if (!forced_fn.empty()) {
        out.forced_tool_name = std::move(forced_fn);
        out.schema_json      = std::move(forced_schema);
    }

    switch (family) {
        case ModelFamily::kNemoChonk:
            out.tool_call_prefix = "[TOOL_CALLS]";
            out.tool_args_prefix = "[ARGS]";
            out.tool_call_suffix.clear();
            break;
        case ModelFamily::kQwen4:
            out.tool_call_prefix = "<tool_call>";
            out.tool_args_prefix.clear();
            out.tool_call_suffix = "</tool_call>";
            break;
        default:
            out.tool_call_prefix.clear();
            out.tool_args_prefix.clear();
            out.tool_call_suffix.clear();
            break;
    }
    return true;
}

// ============================================================================
// OpenAI Logprobs JSON Formatters (Chat Completions & Legacy Completions)
// ============================================================================

inline std::string format_logprob_float(float v) {
    if (!std::isfinite(v)) {
        return (std::isinf(v) && v < 0.0f) ? "-9999.0" : "0.0";
    }
    if (v == 0.0f) return "0.0";
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.7g", static_cast<double>(v));
    std::string s(buf);
    for (char& ch : s) {
        if (ch == ',') ch = '.';
    }
    return s;
}

inline void append_token_bytes_json(std::string_view raw, std::string& out) {
    out.push_back('[');
    for (size_t i = 0; i < raw.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += std::to_string(static_cast<unsigned>(static_cast<unsigned char>(raw[i])));
    }
    out.push_back(']');
}

inline std::string sanitize_token_utf8(std::string_view raw) {
    proto::Utf8StreamDecoder u8;
    std::string s = u8.push(raw);
    s += u8.flush();
    return s;
}

inline std::string format_single_token_logprob_json(
    const TokenLogprobInfo& lp,
    const ITokenizer& tok)
{
    const std::string raw  = tok.decode_token_bytes(lp.token_id, /*skip_special_tokens=*/false);
    const std::string safe = sanitize_token_utf8(raw);

    std::string out;
    out.reserve(96 + lp.top_logprobs.size() * 64);
    out += "{\"token\":" + proto::json_quote(safe) +
           ",\"logprob\":" + format_logprob_float(lp.logprob) +
           ",\"bytes\":";
    append_token_bytes_json(raw, out);
    out += ",\"top_logprobs\":[";
    for (size_t i = 0; i < lp.top_logprobs.size(); ++i) {
        if (i > 0) out.push_back(',');
        const auto& top = lp.top_logprobs[i];
        const std::string traw  = tok.decode_token_bytes(top.token_id, /*skip_special_tokens=*/false);
        const std::string tsafe = sanitize_token_utf8(traw);
        out += "{\"token\":" + proto::json_quote(tsafe) +
               ",\"logprob\":" + format_logprob_float(top.logprob) +
               ",\"bytes\":";
        append_token_bytes_json(traw, out);
        out.push_back('}');
    }
    out += "]}";
    return out;
}

inline std::string format_chat_logprobs_json(
    const std::vector<TokenLogprobInfo>& lps,
    const ITokenizer& tok)
{
    std::string out = "{\"content\":[";
    for (size_t i = 0; i < lps.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += format_single_token_logprob_json(lps[i], tok);
    }
    out += "]}";
    return out;
}

inline std::string format_legacy_completions_logprobs_json(
    const std::vector<TokenLogprobInfo>& lps,
    const ITokenizer& tok)
{
    std::string tokens_arr = "[";
    std::string lps_arr    = "[";
    std::string tops_arr   = "[";
    std::string offs_arr   = "[";
    size_t offset = 0;

    for (size_t i = 0; i < lps.size(); ++i) {
        if (i > 0) {
            tokens_arr.push_back(',');
            lps_arr.push_back(',');
            tops_arr.push_back(',');
            offs_arr.push_back(',');
        }
        const auto& lp = lps[i];
        const std::string raw  = tok.decode_token_bytes(lp.token_id, /*skip_special_tokens=*/false);
        const std::string safe = sanitize_token_utf8(raw);
        tokens_arr += proto::json_quote(safe);
        lps_arr    += format_logprob_float(lp.logprob);
        offs_arr   += std::to_string(offset);
        offset     += safe.size();

        tops_arr.push_back('{');
        for (size_t j = 0; j < lp.top_logprobs.size(); ++j) {
            if (j > 0) tops_arr.push_back(',');
            const auto& top = lp.top_logprobs[j];
            const std::string tsafe = sanitize_token_utf8(
                tok.decode_token_bytes(top.token_id, /*skip_special_tokens=*/false));
            tops_arr += proto::json_quote(tsafe) + ":" + format_logprob_float(top.logprob);
        }
        tops_arr.push_back('}');
    }
    tokens_arr.push_back(']');
    lps_arr.push_back(']');
    tops_arr.push_back(']');
    offs_arr.push_back(']');

    return "{\"tokens\":" + tokens_arr +
           ",\"token_logprobs\":" + lps_arr +
           ",\"top_logprobs\":" + tops_arr +
           ",\"text_offset\":" + offs_arr + "}";
}

// ============================================================================
// OpenAI Finish Reason & SSE JSON Builders (Audit Fix Q11!)
// ============================================================================

inline std::string determine_finish_reason(
    FinishReason eng_reason,
    const std::vector<int32_t>& gen_toks,
    const ITokenizer* tok,
    bool has_tool_calls,
    bool hit_user_stop)
{
    if (has_tool_calls) return "tool_calls";
    if (hit_user_stop)  return "stop";
    if (eng_reason == FinishReason::kLength) return "length";
    if (eng_reason == FinishReason::kStop)   return "stop";
    if (!gen_toks.empty() && tok && tok->is_eos_token(gen_toks.back())) {
        return "stop";
    }
    return "length";
}

inline std::string build_tool_delta_json(const proto::StreamToolCallDelta& td) {
    std::string dj = "{\"tool_calls\":[{\"index\":" + std::to_string(td.index);
    const bool opening = td.is_opening || !td.id.empty();
    if (!td.id.empty()) {
        dj += ",\"id\":" + proto::json_quote(td.id) + ",\"type\":\"function\"";
    }
    dj += ",\"function\":{";
    bool need_comma = false;
    if (!td.name.empty()) {
        dj += "\"name\":" + proto::json_quote(td.name);
        need_comma = true;
    }
    if (opening || !td.arguments_delta.empty() || !need_comma) {
        if (need_comma) dj += ",";
        dj += "\"arguments\":" + proto::json_quote(td.arguments_delta);
    }
    dj += "}}]}";
    return dj;
}

inline std::string build_usage_json(
    int prompt_tokens,
    int completion_tokens,
    int cached_tokens = 0)
{
    const int p = std::max(0, prompt_tokens);
    const int c = std::max(0, completion_tokens);
    const int k = std::max(0, cached_tokens);
    return "{\"prompt_tokens\":" + std::to_string(p) +
           ",\"completion_tokens\":" + std::to_string(c) +
           ",\"total_tokens\":" + std::to_string(p + c) +
           ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(k) + "}}";
}

inline std::string build_chat_sse_chunk(
    std::string_view req_id,
    int64_t created,
    std::string_view model_name,
    std::string_view delta_json,
    const char* finish_reason,
    bool include_usage = false,
    int prompt_tokens = 0,
    int completion_tokens = 0,
    int cached_tokens = 0,
    int choice_index = 0,
    std::string_view logprobs_json = {})
{
    std::string s = "data: {\"id\":" + proto::json_quote(req_id) +
        ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
        ",\"model\":" + proto::json_quote(model_name) +
        ",\"choices\":[{\"index\":" + std::to_string(choice_index) + ",\"delta\":";
    s.append(delta_json);
    if (!logprobs_json.empty()) {
        s += ",\"logprobs\":";
        s.append(logprobs_json);
    }
    s += ",\"finish_reason\":";
    s += finish_reason ? proto::json_quote(finish_reason) : "null";
    s += "}]";
    if (include_usage) {
        s += ",\"usage\":" + build_usage_json(prompt_tokens, completion_tokens, cached_tokens);
    }
    s += "}\n\n";
    return s;
}

inline std::string build_text_sse_chunk(
    std::string_view req_id,
    int64_t created,
    std::string_view model_name,
    std::string_view text,
    const char* finish_reason,
    bool include_usage = false,
    int prompt_tokens = 0,
    int completion_tokens = 0,
    int cached_tokens = 0,
    int choice_index = 0,
    std::string_view logprobs_json = {})
{
    std::string s = "data: {\"id\":" + proto::json_quote(req_id) +
        ",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
        ",\"model\":" + proto::json_quote(model_name) +
        ",\"choices\":[{\"text\":" + proto::json_quote(text) +
        ",\"index\":" + std::to_string(choice_index) + ",\"logprobs\":";
    if (!logprobs_json.empty()) {
        s.append(logprobs_json);
    } else {
        s += "null";
    }
    s += ",\"finish_reason\":";
    s += finish_reason ? proto::json_quote(finish_reason) : "null";
    s += "}]";
    if (include_usage) {
        s += ",\"usage\":" + build_usage_json(prompt_tokens, completion_tokens, cached_tokens);
    }
    s += "}\n\n";
    return s;
}

} // namespace sybila::server
