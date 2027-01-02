#pragma once

#include "sybila/types.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sybila {

// ============================================================================
// Unified One-Command Inference Profiles / Presets (sybila_server & sybila_bench)
//
// Strict 3-layer precedence:
//   1. Binary defaults
//   2. --preset <name> / --profile-file <path.json> (with optional family adaptation)
//   3. Explicit CLI flags (ALWAYS win over preset values!)
// ============================================================================

struct PresetConfig {
    std::string name;
    std::string description;
    std::string category = "rack"; // "mode" (adaptive), "rack" (ready 1-command), "file" (custom JSON)
    bool        is_adaptive_mode = false;

    std::optional<std::string>      model_dir;
    std::optional<std::string>      opt_dir;
    std::optional<std::string>      kernel_backend;
    std::optional<std::string>      served_model_name;
    std::optional<std::string>      host;
    std::optional<int>              port;

    std::optional<int>              tp_size;
    std::optional<int>              pp_size;
    std::optional<int>              dp_size;
    std::optional<int>              ep_size;
    std::optional<std::vector<int>> devices;
    std::optional<int>              spec_k;
    std::optional<int>              max_batch_size;
    std::optional<int>              max_seq_len;
    std::optional<int>              kv_pool_tokens;
    std::optional<int>              prefill_chunk_size;
    std::optional<int>              prefix_cache_slots;
    std::optional<double>           cpu_offload_gib;
    std::optional<int>              burst_steps;
    std::optional<int>              http_workers;

    std::optional<bool>             enable_hipgraph;
    std::optional<bool>             enable_dual_stream;
    std::optional<bool>             enable_track_a_cumask;
    std::optional<int>              track_a_main_cus;
    std::optional<bool>             load_spec;
    std::optional<bool>             load_vision;
    std::optional<bool>             load_ple;
    std::optional<bool>             ple_on_host;
    std::optional<bool>             load_engram;
    std::optional<bool>             enable_hsaco;
    std::optional<bool>             kv_quant;
    std::optional<bool>             idx_fp8;
    std::optional<bool>             enable_short_bypass;
    std::optional<bool>             use_mxfp8_decode;
    std::optional<bool>             quant_lm_head_mxfp8;
    std::optional<int>              vision_max_size;
    std::optional<bool>             verbose;

    std::optional<float>            default_temperature;
    std::optional<float>            default_top_p;
    std::optional<int>              default_top_k;
    std::optional<float>            default_min_p;

    // Dynamic Multi-LoRA & optional startup merge
    std::optional<int>              max_loras;
    std::optional<int>              max_lora_rank;
    std::optional<std::string>      lora_dir;
    std::optional<std::string>      lora_merge_path;
    std::optional<std::vector<std::pair<std::string, std::string>>> loras;
};

// Default directories searched for `profiles/<name>.json` (relative to cwd + exe_dir + repo default).
std::vector<std::string> default_profile_search_dirs(const char* argv0 = nullptr);

// Built-in universal hardware-/path-agnostic mode presets: speed, multiagent, longctx, debug.
// Model- & deployment-specific profiles (including TP+EP profiles) live under `profiles/<name>.json`.
std::vector<PresetConfig> builtin_presets();

// Parse a single JSON profile string (supports optional `"extends": "<preset_name>"`).
bool parse_preset_json(
    std::string_view json_text,
    PresetConfig& out,
    std::string* err = nullptr,
    const std::vector<std::string>& search_dirs = {});

// Load a custom user JSON profile file (`--profile-file <path.json>`).
bool load_preset_file(
    const std::string& path,
    PresetConfig& out,
    std::string* err = nullptr,
    const std::vector<std::string>& search_dirs = {});

// Resolve `--preset <name>`: checks `<dir>/<name>.json` in `search_dirs` first, then built-in registry.
bool resolve_preset(
    const std::string& name,
    PresetConfig& out,
    std::string* err = nullptr,
    const std::vector<std::string>& search_dirs = {});

// Merge `overlay` onto `base` (only fields set in `overlay` overwrite `base`).
void merge_preset_overlay(PresetConfig& base, const PresetConfig& overlay);

// Adapt generic mode presets (`speed`, `multiagent`, `longctx`, `debug`) to the auto-detected ModelFamily,
// visible GPU count, and per-GPU VRAM capacity (only fills fields not already explicitly pinned in `preset`).
void adapt_preset_for_family(
    PresetConfig& preset,
    ModelFamily family,
    int visible_dev_count = 1,
    size_t vram_bytes_per_gpu = 0);

// Discover & return all available presets (built-ins merged with any `profiles/*.json` overrides/extras).
std::vector<PresetConfig> list_all_presets(const std::vector<std::string>& search_dirs = {});

// Format a clean human-readable CLI table for `--list-presets`.
std::string format_presets_table(const std::vector<PresetConfig>& presets);

} // namespace sybila
