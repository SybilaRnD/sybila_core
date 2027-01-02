#include "sybila/detail/dtype_conv.hpp"
#include "sybila/lora.hpp"
#include "sybila/ops.h"
#include "runtime/mini_json.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <utility>

namespace sybila {

namespace {

using json::JsonValue;
namespace fs = std::filesystem;

bool match_target_suffix(std::string_view mod, LoraTarget& out) noexcept {
    if (mod == "q_proj" || mod == "wq")                   { out = LoraTarget::kQProj;      return true; }
    if (mod == "k_proj" || mod == "wk")                   { out = LoraTarget::kKProj;      return true; }
    if (mod == "v_proj" || mod == "wv")                   { out = LoraTarget::kVProj;      return true; }
    if (mod == "o_proj" || mod == "wo" || mod == "out_proj") { out = LoraTarget::kOProj;   return true; }
    if (mod == "gate_proj" || mod == "w1")                { out = LoraTarget::kGateProj;   return true; }
    if (mod == "up_proj" || mod == "w3")                  { out = LoraTarget::kUpProj;     return true; }
    if (mod == "down_proj" || mod == "w2")                { out = LoraTarget::kDownProj;   return true; }
    if (mod == "qkv_proj" || mod == "wqkv")               { out = LoraTarget::kQkvProj;    return true; }
    if (mod == "gate_up_proj" || mod == "w13")            { out = LoraTarget::kGateUpProj; return true; }
    if (mod == "q_a_proj")                                { out = LoraTarget::kQAProj;     return true; }
    if (mod == "q_b_proj")                                { out = LoraTarget::kQBProj;     return true; }
    if (mod == "kv_a_proj_with_mqa")                      { out = LoraTarget::kKvAProj;    return true; }
    if (mod == "kv_b_proj")                               { out = LoraTarget::kKvBProj;    return true; }
    return false;
}

void transpose_bf16_matrix(const std::vector<uint16_t>& src, int rows, int cols,
                           std::vector<uint16_t>& dst) {
    dst.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[static_cast<size_t>(c) * static_cast<size_t>(rows) + static_cast<size_t>(r)] =
                src[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)];
        }
    }
}

bool load_and_prepare_lora_pair(const SafetensorsIndex& ckpt,
                                const LoraAdapterConfig& cfg,
                                const std::string& a_name,
                                const std::string& b_name,
                                std::vector<uint16_t>& bf16_a,
                                std::vector<uint16_t>& bf16_b,
                                int& in_dim,
                                int& out_dim,
                                bool& shape_ok,
                                std::string* err) {
    shape_ok = false;
    const SafetensorEntry* ea = ckpt.find(a_name);
    const SafetensorEntry* eb = ckpt.find(b_name);
    if (!ea || !eb || ea->shape.size() != 2 || eb->shape.size() != 2) return true;

    std::vector<uint8_t> raw_a, raw_b;
    if (!ckpt.read_tensor_host(a_name, raw_a, err) ||
        !ckpt.read_tensor_host(b_name, raw_b, err) ||
        !convert_tensor_bytes_to_bf16(raw_a, ea->dtype, bf16_a, err) ||
        !convert_tensor_bytes_to_bf16(raw_b, eb->dtype, bf16_b, err)) {
        return false;
    }

    int r_a = static_cast<int>(ea->shape[0]);
    in_dim  = static_cast<int>(ea->shape[1]);
    out_dim = static_cast<int>(eb->shape[0]);
    int r_b = static_cast<int>(eb->shape[1]);
    if (cfg.fan_in_fan_out) {
        std::vector<uint16_t> ta, tb;
        transpose_bf16_matrix(bf16_a, r_a, in_dim, ta);
        transpose_bf16_matrix(bf16_b, out_dim, r_b, tb);
        bf16_a = std::move(ta);
        bf16_b = std::move(tb);
        std::swap(r_a, in_dim);
        std::swap(out_dim, r_b);
    }
    shape_ok = (r_a == cfg.r && r_b == cfg.r && in_dim > 0 && out_dim > 0);
    return true;
}

} // namespace

// ============================================================================
// Pure-CPU PEFT Config, Naming, Discovery & TP-Sharding Helpers
// ============================================================================

float LoraAdapterConfig::effective_scale() const noexcept {
    if (r <= 0 || !std::isfinite(lora_alpha)) return 0.0f;
    if (use_rslora) {
        return lora_alpha / std::sqrt(static_cast<float>(r));
    }
    return lora_alpha / static_cast<float>(r);
}

bool is_valid_lora_name(std::string_view name) noexcept {
    if (name.empty() || name.size() > 64) return false;
    if (name == "." || name == ".." || name.find("..") != std::string_view::npos) return false;
    for (unsigned char c : name) {
        const bool ok = std::isalnum(c) || c == '_' || c == '-' || c == '.';
        if (!ok) return false;
    }
    return true;
}

std::string derive_lora_name_from_path(std::string_view path) {
    while (!path.empty() && (path.back() == '/' || path.back() == '\\')) {
        path.remove_suffix(1);
    }
    const size_t slash = path.find_last_of("/\\");
    std::string_view base = (slash == std::string_view::npos) ? path : path.substr(slash + 1);
    std::string out;
    out.reserve(base.size());
    for (unsigned char c : base) {
        if (std::isalnum(c) || c == '_' || c == '-' || c == '.') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('_');
        }
    }
    if (out.size() > 64) out.resize(64);
    return out;
}

bool split_model_lora_spec(std::string_view spec,
                           std::string& out_base,
                           std::string& out_lora) {
    out_base.clear();
    out_lora.clear();
    if (spec.empty()) return false;
    const size_t colon = spec.rfind(':');
    if (colon == std::string_view::npos) {
        out_base.assign(spec);
        return true;
    }
    const std::string_view lhs = spec.substr(0, colon);
    const std::string_view rhs = spec.substr(colon + 1);
    if (lhs.empty() || !is_valid_lora_name(rhs)) {
        out_base.assign(spec);
        return true;
    }
    out_base.assign(lhs);
    out_lora.assign(rhs);
    return true;
}

bool parse_lora_cli_spec(std::string_view spec,
                         std::string& out_name,
                         std::string& out_path,
                         std::string* err) {
    out_name.clear();
    out_path.clear();
    if (spec.empty()) {
        if (err) *err = "Empty --lora specification";
        return false;
    }
    const size_t eq = spec.find('=');
    if (eq != std::string_view::npos) {
        out_name.assign(spec.substr(0, eq));
        out_path.assign(spec.substr(eq + 1));
    } else {
        out_path.assign(spec);
        out_name = derive_lora_name_from_path(spec);
    }
    if (!is_valid_lora_name(out_name)) {
        if (err) *err = "Invalid LoRA adapter name '" + out_name + "' (use [A-Za-z0-9._-], 1..64 chars)";
        return false;
    }
    if (out_path.empty()) {
        if (err) *err = "Missing path for LoRA adapter '" + out_name + "'";
        return false;
    }
    return true;
}

bool parse_peft_adapter_config_json(std::string_view json_text,
                                    LoraAdapterConfig& out,
                                    std::string* err) {
    JsonValue root;
    std::string jerr;
    if (!json::parse(json_text.data(), json_text.size(), root, &jerr) || !root.is_object()) {
        if (err) *err = "Invalid adapter_config.json: " + jerr;
        return false;
    }

    LoraAdapterConfig cfg;
    if (const auto* j = root.get("peft_type"); j && j->is_string()) {
        cfg.peft_type = j->sval;
    }
    if (cfg.peft_type != "LORA" && cfg.peft_type != "lora") {
        if (err) *err = "Unsupported peft_type '" + cfg.peft_type + "' (expected LORA)";
        return false;
    }
    if (const auto* j = root.get("r"); j && j->is_number()) {
        cfg.r = j->as_int(0);
    }
    if (cfg.r <= 0 || cfg.r > 256) {
        if (err) *err = "Invalid LoRA rank r=" + std::to_string(cfg.r) + " (expected 1..256)";
        return false;
    }
    if (const auto* j = root.get("lora_alpha"); j && j->is_number()) {
        cfg.lora_alpha = j->as_float(static_cast<float>(cfg.r));
    } else {
        cfg.lora_alpha = static_cast<float>(cfg.r);
    }
    if (!std::isfinite(cfg.lora_alpha)) {
        if (err) *err = "Non-finite lora_alpha";
        return false;
    }
    if (const auto* j = root.get("use_rslora"); j && j->is_bool()) {
        cfg.use_rslora = j->bval;
    }
    if (const auto* j = root.get("use_dora"); j && j->is_bool()) {
        cfg.use_dora = j->bval;
        if (cfg.use_dora) {
            if (err) *err = "DoRA (use_dora=true) is not supported yet; export standard LoRA or rsLoRA";
            return false;
        }
    }
    if (const auto* j = root.get("fan_in_fan_out"); j && j->is_bool()) {
        cfg.fan_in_fan_out = j->bval;
    }
    if (const auto* j = root.get("base_model_name_or_path"); j && j->is_string()) {
        cfg.base_model_name = j->sval;
    }
    if (const auto* j = root.get("target_modules"); j) {
        if (j->is_array()) {
            for (const auto& item : j->aval) {
                if (item.is_string() && !item.sval.empty()) {
                    cfg.target_modules.push_back(item.sval);
                }
            }
        } else if (j->is_string() && !j->sval.empty()) {
            cfg.target_modules.push_back(j->sval);
        }
    }

    out = std::move(cfg);
    return true;
}

bool load_peft_adapter_config_file(const std::string& adapter_dir,
                                   LoraAdapterConfig& out,
                                   std::string* err) {
    fs::path cfg_path = fs::path(adapter_dir) / "adapter_config.json";
    std::ifstream ifs(cfg_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Cannot open " + cfg_path.string();
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0 || sz > 4 * 1024 * 1024) {
        if (err) *err = "Invalid adapter_config.json file size";
        return false;
    }
    std::string content(static_cast<size_t>(sz), '\0');
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(content.data(), sz)) {
        if (err) *err = "Failed reading " + cfg_path.string();
        return false;
    }
    return parse_peft_adapter_config_json(content, out, err);
}

ParsedPeftTensorKey parse_peft_tensor_name(std::string_view tensor_name) noexcept {
    ParsedPeftTensorKey res{};

    // Split on '.' into tokens
    std::string_view parts[24];
    int n = 0;
    size_t pos = 0;
    while (pos <= tensor_name.size() && n < 24) {
        const size_t dot = tensor_name.find('.', pos);
        if (dot == std::string_view::npos) {
            parts[n++] = tensor_name.substr(pos);
            break;
        }
        parts[n++] = tensor_name.substr(pos, dot - pos);
        pos = dot + 1;
    }
    if (n < 4) return res;

    // Last segment must be "weight"
    if (parts[n - 1] != "weight") return res;

    // Locate lora_A or lora_B (supports both `.lora_A.weight` and `.lora_A.default.weight`!)
    int lora_idx = -1;
    bool is_b = false;
    for (int i = n - 2; i >= 1; --i) {
        if (parts[i] == "lora_A" || parts[i] == "lora_a") {
            lora_idx = i;
            is_b = false;
            break;
        }
        if (parts[i] == "lora_B" || parts[i] == "lora_b") {
            lora_idx = i;
            is_b = true;
            break;
        }
    }
    if (lora_idx < 2) return res;

    // Ignore per-expert LoRA (experts.<id>.*) in dense/attention projection table
    for (int i = 0; i < lora_idx; ++i) {
        if (parts[i] == "experts" || parts[i] == "vision_model" || parts[i] == "visual") {
            return res;
        }
    }

    // Module name sits directly before lora_A / lora_B
    LoraTarget target = LoraTarget::kCount;
    if (!match_target_suffix(parts[lora_idx - 1], target)) {
        return res;
    }

    // Find layer index directly after "layers" (or "h" / "blocks")
    int layer = -1;
    for (int i = 0; i + 1 < lora_idx; ++i) {
        if (parts[i] == "layers" || parts[i] == "blocks" || parts[i] == "h") {
            const std::string_view num = parts[i + 1];
            if (!num.empty()) {
                int val = 0;
                bool ok = true;
                for (unsigned char c : num) {
                    if (c < '0' || c > '9') { ok = false; break; }
                    val = val * 10 + static_cast<int>(c - '0');
                    if (val > 4096) { ok = false; break; }
                }
                if (ok) {
                    layer = val;
                    break;
                }
            }
        }
    }
    if (layer < 0) return res;

    res.valid  = true;
    res.layer  = layer;
    res.target = target;
    res.is_b   = is_b;
    return res;
}

std::vector<std::pair<std::string, std::string>> discover_lora_adapters(const std::string& lora_dir) {
    std::vector<std::pair<std::string, std::string>> found;
    if (lora_dir.empty()) return found;
    std::error_code ec;
    if (!fs::exists(lora_dir, ec) || !fs::is_directory(lora_dir, ec)) return found;

    // Also allow `lora_dir` itself to be a single adapter directory!
    if (fs::exists(fs::path(lora_dir) / "adapter_config.json", ec)) {
        const std::string nm = derive_lora_name_from_path(lora_dir);
        if (is_valid_lora_name(nm)) {
            found.emplace_back(nm, lora_dir);
        }
        return found;
    }

    for (const auto& entry : fs::directory_iterator(lora_dir, ec)) {
        if (!entry.is_directory(ec)) continue;
        const fs::path cfg = entry.path() / "adapter_config.json";
        if (!fs::exists(cfg, ec)) continue;
        const std::string nm = derive_lora_name_from_path(entry.path().string());
        if (is_valid_lora_name(nm)) {
            found.emplace_back(nm, entry.path().string());
        }
    }
    std::sort(found.begin(), found.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    return found;
}

bool convert_tensor_bytes_to_bf16(const std::vector<uint8_t>& raw,
                                  DType dtype,
                                  std::vector<uint16_t>& out_bf16,
                                  std::string* err) {
    size_t elem_bytes = 0;
    const char* align_err = nullptr;
    if (dtype == DType::kBF16)      { elem_bytes = 2; align_err = "Odd byte size for BF16 tensor"; }
    else if (dtype == DType::kFP32) { elem_bytes = 4; align_err = "Unaligned byte size for F32 tensor"; }
    else if (dtype == DType::kFP16) { elem_bytes = 2; align_err = "Odd byte size for F16 tensor"; }
    else {
        if (err) *err = "Unsupported LoRA tensor dtype (expected BF16, F16, or F32)";
        return false;
    }
    if ((raw.size() % elem_bytes) != 0ULL) {
        if (err) *err = align_err;
        return false;
    }
    const size_t n = raw.size() / elem_bytes;
    out_bf16.resize(n);
    convert_raw_to_bf16_cpu(raw.data(), dtype, out_bf16.data(), n);
    return true;
}

void slice_lora_a_for_tp(const uint16_t* full_a, int r, int in_dim,
                         LoraShardMode mode, int tp_rank, int tp_size,
                         std::vector<uint16_t>& out_a_local) {
    if (tp_size <= 1 || mode != LoraShardMode::kRowParallel) {
        out_a_local.assign(full_a, full_a + static_cast<size_t>(r) * static_cast<size_t>(in_dim));
        return;
    }
    const int in_local = in_dim / tp_size;
    const int col_off  = tp_rank * in_local;
    out_a_local.resize(static_cast<size_t>(r) * static_cast<size_t>(in_local));
    for (int row = 0; row < r; ++row) {
        std::memcpy(
            out_a_local.data() + static_cast<size_t>(row) * static_cast<size_t>(in_local),
            full_a + static_cast<size_t>(row) * static_cast<size_t>(in_dim) + static_cast<size_t>(col_off),
            static_cast<size_t>(in_local) * sizeof(uint16_t));
    }
}

void slice_lora_b_for_tp(const uint16_t* full_b, int out_dim, int r,
                         LoraShardMode mode, int tp_rank, int tp_size,
                         std::vector<uint16_t>& out_b_local) {
    if (tp_size <= 1 || mode != LoraShardMode::kColParallel) {
        out_b_local.assign(full_b, full_b + static_cast<size_t>(out_dim) * static_cast<size_t>(r));
        return;
    }
    const int out_local = out_dim / tp_size;
    const int row_off   = tp_rank * out_local;
    out_b_local.assign(
        full_b + static_cast<size_t>(row_off) * static_cast<size_t>(r),
        full_b + static_cast<size_t>(row_off + out_local) * static_cast<size_t>(r));
}

// ============================================================================
// LoraRuntimeView::apply (Hot-Path Zero-Overhead Dispatch!)
// ============================================================================

void LoraRuntimeView::apply(int layer,
                            LoraTarget target,
                            const void* x_bf16,
                            int32_t x_stride,
                            int32_t x_col_offset,
                            void* y_out,
                            int32_t y_stride,
                            int32_t y_col_offset,
                            int32_t num_tokens,
                            int32_t in_dim,
                            int32_t out_dim,
                            bool y_is_f32,
                            hipStream_t stream) const noexcept {
    if (!has_module(layer, target) || num_tokens <= 0 || in_dim <= 0 || out_dim <= 0) {
        return;
    }
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    const int idx = layer * kLoraTargetCount + static_cast<int>(target);
    if (module_in_dim && module_out_dim &&
        (module_in_dim[idx] != in_dim || module_out_dim[idx] != out_dim)) {
        return; // Strict shape safety guard: never read OOB on mismatched adapter tensor dims!
    }
    const void* const* a_ptrs = a_ptrs_table[idx];
    const void* const* b_ptrs = b_ptrs_table[idx];
    if (!a_ptrs || !b_ptrs || !tmp_f32 || !tok_lora_slots) return;

    sybila_lora_shrink_bf16(
        x_bf16, x_stride, x_col_offset,
        a_ptrs, slot_ranks_dev, slot_scales_dev, tok_lora_slots,
        tmp_f32, num_tokens, in_dim, max_slots, max_rank, stream);
    sybila_lora_expand_add_bf16(
        tmp_f32, b_ptrs, slot_ranks_dev, tok_lora_slots,
        y_out, y_stride, y_col_offset, num_tokens, out_dim,
        max_slots, max_rank, y_is_f32 ? 1 : 0, stream);
#else
    (void)x_bf16; (void)x_stride; (void)x_col_offset;
    (void)y_out; (void)y_stride; (void)y_col_offset;
    (void)y_is_f32; (void)stream;
#endif
}

// ============================================================================
// LoraManager Implementation (Multi-Rank Fixed-Address Pool + Hot-Load/Unload)
// ============================================================================

LoraManager::LoraManager() = default;

LoraManager::~LoraManager() {
    shutdown();
}

bool LoraManager::init(GpuContext* ctx, int num_layers, int max_loras, int max_rank, int max_toks,
                       int num_kv_heads) {
    std::lock_guard<std::mutex> lk(mu_);
    if (initialized_) {
        return true;
    }
    ctx_          = ctx;
    num_layers_   = std::max(1, num_layers);
    num_kv_heads_ = std::max(0, num_kv_heads);
    max_loras_    = std::clamp(max_loras, 1, kMaxLoraSlots);
    max_rank_     = std::clamp(max_rank, 1, 256);
    max_toks_     = std::max(64, max_toks);
    total_ranks_ = (ctx != nullptr) ? std::max(1, ctx->total_ranks) : 1;
    next_uid_    = 1;
    loaded_count_.store(0, std::memory_order_release);
    topology_version_.store(0, std::memory_order_release);

    const size_t n_mods = static_cast<size_t>(num_layers_) * static_cast<size_t>(kLoraTargetCount);
    slots_.clear();
    slots_.resize(static_cast<size_t>(max_loras_));
    global_module_mask_.assign(n_mods, 0u);
    global_module_in_dim_.assign(n_mods, 0);
    global_module_out_dim_.assign(n_mods, 0);

    ranks_.clear();
    ranks_.resize(static_cast<size_t>(total_ranks_));

    for (int r = 0; r < total_ranks_; ++r) {
        auto& rt = ranks_[static_cast<size_t>(r)];
        rt.device_id = (ctx != nullptr) ? ctx->cfg.device_ids[static_cast<size_t>(r)] : 0;
        rt.h_a_ptrs.assign(n_mods * static_cast<size_t>(max_loras_), nullptr);
        rt.h_b_ptrs.assign(n_mods * static_cast<size_t>(max_loras_), nullptr);
        rt.a_ptrs_table.assign(n_mods, nullptr);
        rt.b_ptrs_table.assign(n_mods, nullptr);

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
        if (ctx != nullptr) {
            if (hipSetDevice(rt.device_id) != hipSuccess) return false;
            const size_t ptr_pool_bytes = n_mods * static_cast<size_t>(max_loras_) * sizeof(const void*);
            if (hipMalloc(&rt.tok_lora_slots, static_cast<size_t>(max_toks_) * sizeof(int32_t)) != hipSuccess ||
                hipMalloc(&rt.tmp_f32, static_cast<size_t>(max_toks_) * static_cast<size_t>(max_rank_) * sizeof(float)) != hipSuccess ||
                hipMalloc(&rt.slot_ranks_dev, static_cast<size_t>(max_loras_) * sizeof(int32_t)) != hipSuccess ||
                hipMalloc(&rt.slot_scales_dev, static_cast<size_t>(max_loras_) * sizeof(float)) != hipSuccess ||
                hipMalloc(&rt.a_ptrs_pool, ptr_pool_bytes) != hipSuccess ||
                hipMalloc(&rt.b_ptrs_pool, ptr_pool_bytes) != hipSuccess) {
                return false;
            }
            (void)hipMemset(rt.tok_lora_slots, 0xFF, static_cast<size_t>(max_toks_) * sizeof(int32_t));
            (void)hipMemset(rt.slot_ranks_dev, 0, static_cast<size_t>(max_loras_) * sizeof(int32_t));
            (void)hipMemset(rt.slot_scales_dev, 0, static_cast<size_t>(max_loras_) * sizeof(float));
            (void)hipMemset(rt.a_ptrs_pool, 0, ptr_pool_bytes);
            (void)hipMemset(rt.b_ptrs_pool, 0, ptr_pool_bytes);

            for (size_t m = 0; m < n_mods; ++m) {
                rt.a_ptrs_table[m] = rt.a_ptrs_pool + m * static_cast<size_t>(max_loras_);
                rt.b_ptrs_table[m] = rt.b_ptrs_pool + m * static_cast<size_t>(max_loras_);
            }
        }
#endif
    }

    initialized_ = true;
    return true;
}

void LoraManager::shutdown() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) return;

    for (int s = 0; s < static_cast<int>(slots_.size()); ++s) {
        if (slots_[static_cast<size_t>(s)].occupied) {
            free_slot_locked(s);
        }
    }

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    if (ctx_ != nullptr) {
        for (auto& rt : ranks_) {
            (void)hipSetDevice(rt.device_id);
            if (rt.tok_lora_slots)  { (void)hipFree(rt.tok_lora_slots);  rt.tok_lora_slots  = nullptr; }
            if (rt.tmp_f32)         { (void)hipFree(rt.tmp_f32);         rt.tmp_f32         = nullptr; }
            if (rt.slot_ranks_dev)  { (void)hipFree(rt.slot_ranks_dev);  rt.slot_ranks_dev  = nullptr; }
            if (rt.slot_scales_dev) { (void)hipFree(rt.slot_scales_dev); rt.slot_scales_dev = nullptr; }
            if (rt.a_ptrs_pool)     { (void)hipFree(rt.a_ptrs_pool);     rt.a_ptrs_pool     = nullptr; }
            if (rt.b_ptrs_pool)     { (void)hipFree(rt.b_ptrs_pool);     rt.b_ptrs_pool     = nullptr; }
        }
    }
#endif
    ranks_.clear();
    slots_.clear();
    global_module_mask_.clear();
    global_module_in_dim_.clear();
    global_module_out_dim_.clear();
    loaded_count_.store(0, std::memory_order_release);
    initialized_ = false;
    ctx_ = nullptr;
}

void LoraManager::free_slot_locked(int slot_id) {
    if (slot_id < 0 || slot_id >= static_cast<int>(slots_.size())) return;
    auto& sl = slots_[static_cast<size_t>(slot_id)];
    const size_t n_mods = static_cast<size_t>(num_layers_) * static_cast<size_t>(kLoraTargetCount);

    for (int r = 0; r < total_ranks_; ++r) {
        auto& rt = ranks_[static_cast<size_t>(r)];
        for (size_t m = 0; m < n_mods; ++m) {
            rt.h_a_ptrs[m * static_cast<size_t>(max_loras_) + static_cast<size_t>(slot_id)] = nullptr;
            rt.h_b_ptrs[m * static_cast<size_t>(max_loras_) + static_cast<size_t>(slot_id)] = nullptr;
        }
    }

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    if (ctx_ != nullptr) {
        for (int r = 0; r < total_ranks_; ++r) {
            (void)hipSetDevice(ranks_[static_cast<size_t>(r)].device_id);
            if (ctx_->main_streams[r])     (void)hipStreamSynchronize(ctx_->main_streams[r]);
            if (ctx_->main_dec_streams[r]) (void)hipStreamSynchronize(ctx_->main_dec_streams[r]);
            for (void* p : sl.rank_gpu_allocs[r]) {
                if (p) (void)hipFree(p);
            }
            sl.rank_gpu_allocs[r].clear();
        }
    }
#endif
    sl.occupied        = false;
    sl.unloading       = false;
    sl.uid             = 0;
    sl.name.clear();
    sl.path.clear();
    sl.active_requests = 0;
    sl.num_modules     = 0;
    sl.vram_bytes      = 0;
    sl.populated_mask.clear();
    sl.populated_in_dim.clear();
    sl.populated_out_dim.clear();
}

void LoraManager::rebuild_module_mask_locked() {
    const size_t n_mods = static_cast<size_t>(num_layers_) * static_cast<size_t>(kLoraTargetCount);
    global_module_mask_.assign(n_mods, 0u);
    global_module_in_dim_.assign(n_mods, 0);
    global_module_out_dim_.assign(n_mods, 0);
    int cnt = 0;
    for (const auto& sl : slots_) {
        if (!sl.occupied) continue;
        ++cnt;
        for (size_t m = 0; m < n_mods && m < sl.populated_mask.size(); ++m) {
            if (!sl.populated_mask[m]) continue;
            if (global_module_mask_[m] == 0u) {
                global_module_mask_[m]    = 1u;
                global_module_in_dim_[m]  = sl.populated_in_dim[m];
                global_module_out_dim_[m] = sl.populated_out_dim[m];
            } else if (global_module_in_dim_[m] != sl.populated_in_dim[m] ||
                       global_module_out_dim_[m] != sl.populated_out_dim[m]) {
                // Conflicting dims across adapters for same module -> mark invalid (-1) to prevent OOB
                global_module_in_dim_[m]  = -1;
                global_module_out_dim_[m] = -1;
            }
        }
    }
    loaded_count_.store(cnt, std::memory_order_release);
    topology_version_.fetch_add(1ULL, std::memory_order_release);
}

void LoraManager::sync_rank_tables_locked() {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    if (ctx_ == nullptr) return;
    std::vector<int32_t> h_ranks(static_cast<size_t>(max_loras_), 0);
    std::vector<float>   h_scales(static_cast<size_t>(max_loras_), 0.0f);
    for (int s = 0; s < max_loras_; ++s) {
        const auto& sl = slots_[static_cast<size_t>(s)];
        if (sl.occupied) {
            h_ranks[static_cast<size_t>(s)]  = sl.cfg.r;
            h_scales[static_cast<size_t>(s)] = sl.cfg.effective_scale();
        }
    }
    const size_t ptr_pool_bytes =
        static_cast<size_t>(num_layers_) * static_cast<size_t>(kLoraTargetCount) *
        static_cast<size_t>(max_loras_) * sizeof(const void*);
    for (int r = 0; r < total_ranks_; ++r) {
        auto& rt = ranks_[static_cast<size_t>(r)];
        (void)hipSetDevice(rt.device_id);
        (void)hipMemcpy(rt.slot_ranks_dev, h_ranks.data(),
                        h_ranks.size() * sizeof(int32_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(rt.slot_scales_dev, h_scales.data(),
                        h_scales.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(rt.a_ptrs_pool, rt.h_a_ptrs.data(),
                        ptr_pool_bytes, hipMemcpyHostToDevice);
        (void)hipMemcpy(rt.b_ptrs_pool, rt.h_b_ptrs.data(),
                        ptr_pool_bytes, hipMemcpyHostToDevice);
    }
#endif
}

bool LoraManager::load_adapter(const std::string& name,
                               const std::string& adapter_dir,
                               std::string* err) {
    if (!is_valid_lora_name(name)) {
        if (err) *err = "Invalid adapter name '" + name + "'";
        return false;
    }

    LoraAdapterConfig cfg;
    if (!load_peft_adapter_config_file(adapter_dir, cfg, err)) {
        return false;
    }

    SafetensorsIndex ckpt;
    if (!ckpt.open(adapter_dir, err)) {
        return false;
    }

    // Group matched (layer, target) -> (a_key, b_key)
    struct PairKeys {
        std::string a_name;
        std::string b_name;
    };
    std::map<std::pair<int, int>, PairKeys> pairs;
    for (const auto& [tname, entry] : ckpt.tensors()) {
        (void)entry;
        const ParsedPeftTensorKey pk = parse_peft_tensor_name(tname);
        if (!pk.valid) continue;
        if (pk.layer >= num_layers_) continue;
        auto& p = pairs[{pk.layer, static_cast<int>(pk.target)}];
        if (pk.is_b) p.b_name = tname;
        else         p.a_name = tname;
    }

    if (pairs.empty()) {
        if (err) *err = "No compatible LoRA A/B tensor pairs found in '" + adapter_dir + "'";
        return false;
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) {
        if (err) *err = "LoraManager not initialized";
        return false;
    }
    if (cfg.r > max_rank_) {
        if (err) {
            *err = "Adapter rank r=" + std::to_string(cfg.r) +
                   " exceeds configured --max-lora-rank=" + std::to_string(max_rank_);
        }
        return false;
    }

    // Idempotent check & free slot search
    int free_slot = -1;
    for (int s = 0; s < max_loras_; ++s) {
        const auto& sl = slots_[static_cast<size_t>(s)];
        if (sl.occupied && !sl.unloading && sl.name == name) {
            if (sl.path == adapter_dir) return true;
            if (err) *err = "Adapter name '" + name + "' is already loaded from a different path";
            return false;
        }
        if (!sl.occupied && free_slot < 0) free_slot = s;
    }
    if (free_slot < 0) {
        if (err) *err = "All " + std::to_string(max_loras_) + " LoRA slots are full (unload one or raise --max-loras)";
        return false;
    }

    auto& sl = slots_[static_cast<size_t>(free_slot)];
    const size_t n_mods = static_cast<size_t>(num_layers_) * static_cast<size_t>(kLoraTargetCount);
    sl.populated_mask.assign(n_mods, 0u);
    sl.populated_in_dim.assign(n_mods, 0);
    sl.populated_out_dim.assign(n_mods, 0);

    const int tp_size = (ctx_ != nullptr) ? std::max(1, ctx_->tp_size) : 1;
    const int pp_size = (ctx_ != nullptr) ? std::max(1, ctx_->pp_size) : 1;
    size_t total_vram = 0;
    int loaded_mods = 0;

    for (const auto& [lt, pk] : pairs) {
        if (pk.a_name.empty() || pk.b_name.empty()) continue;
        const int layer = lt.first;
        const LoraTarget target = static_cast<LoraTarget>(lt.second);

        std::vector<uint16_t> bf16_a, bf16_b;
        int in_dim = 0, out_dim = 0;
        bool shape_ok = false;
        if (!load_and_prepare_lora_pair(ckpt, cfg, pk.a_name, pk.b_name,
                                        bf16_a, bf16_b, in_dim, out_dim, shape_ok, err)) {
            free_slot_locked(free_slot);
            return false;
        }
        if (!shape_ok) continue;

        LoraShardMode smode = lora_target_shard_mode(target);
        int eff_tp = tp_size;
        if ((target == LoraTarget::kKProj || target == LoraTarget::kVProj) &&
            num_kv_heads_ > 0 && num_kv_heads_ < tp_size) {
            eff_tp = num_kv_heads_;
            if (eff_tp == 1) smode = LoraShardMode::kReplicated;
        }
        if (smode == LoraShardMode::kColParallel && (out_dim % eff_tp != 0)) continue;
        if (smode == LoraShardMode::kRowParallel && (in_dim % tp_size != 0)) continue;

        const size_t mod_idx = static_cast<size_t>(layer) * static_cast<size_t>(kLoraTargetCount) +
                               static_cast<size_t>(target);
        const int in_local  = (smode == LoraShardMode::kRowParallel) ? (in_dim / tp_size) : in_dim;
        const int out_local = (smode == LoraShardMode::kColParallel) ? (out_dim / eff_tp) : out_dim;
        sl.populated_mask[mod_idx]    = 1u;
        sl.populated_in_dim[mod_idx]  = in_local;
        sl.populated_out_dim[mod_idx] = out_local;
        ++loaded_mods;

        for (int rank = 0; rank < total_ranks_; ++rank) {
            const int stage   = (ctx_ != nullptr) ? ctx_->stage_of(rank) : 0;
            const int tp_rank = (ctx_ != nullptr) ? ctx_->tp_rank_of(rank) : 0;
            const StageLayerRange lrange = layer_range_for_stage(num_layers_, pp_size, stage);
            if (!lrange.contains(layer)) continue;

            const int eff_tp_rank = (eff_tp == tp_size) ? tp_rank : ((tp_rank * eff_tp) / tp_size);
            std::vector<uint16_t> local_a, local_b;
            slice_lora_a_for_tp(bf16_a.data(), cfg.r, in_dim, smode, eff_tp_rank, eff_tp, local_a);
            slice_lora_b_for_tp(bf16_b.data(), out_dim, cfg.r, smode, eff_tp_rank, eff_tp, local_b);

            const size_t bytes_a = local_a.size() * sizeof(uint16_t);
            const size_t bytes_b = local_b.size() * sizeof(uint16_t);
            total_vram += bytes_a + bytes_b;

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
            if (ctx_ != nullptr) {
                auto& rt = ranks_[static_cast<size_t>(rank)];
                if (hipSetDevice(rt.device_id) != hipSuccess) {
                    free_slot_locked(free_slot);
                    if (err) *err = "hipSetDevice failed during LoRA load";
                    return false;
                }
                void* dev_a = nullptr;
                void* dev_b = nullptr;
                if (hipMalloc(&dev_a, bytes_a) != hipSuccess || hipMalloc(&dev_b, bytes_b) != hipSuccess) {
                    if (dev_a) (void)hipFree(dev_a);
                    if (dev_b) (void)hipFree(dev_b);
                    free_slot_locked(free_slot);
                    if (err) *err = "GPU OOM allocating LoRA adapter '" + name + "'";
                    return false;
                }
                (void)hipMemcpy(dev_a, local_a.data(), bytes_a, hipMemcpyHostToDevice);
                (void)hipMemcpy(dev_b, local_b.data(), bytes_b, hipMemcpyHostToDevice);
                sl.rank_gpu_allocs[rank].push_back(dev_a);
                sl.rank_gpu_allocs[rank].push_back(dev_b);
                rt.h_a_ptrs[mod_idx * static_cast<size_t>(max_loras_) + static_cast<size_t>(free_slot)] = dev_a;
                rt.h_b_ptrs[mod_idx * static_cast<size_t>(max_loras_) + static_cast<size_t>(free_slot)] = dev_b;
            }
#endif
        }
    }

    if (loaded_mods == 0) {
        free_slot_locked(free_slot);
        if (err) *err = "Adapter '" + name + "' matched 0 valid layers/shapes for this model";
        return false;
    }

    sl.occupied        = true;
    sl.unloading       = false;
    sl.uid             = next_uid_++;
    sl.name            = name;
    sl.path            = adapter_dir;
    sl.cfg             = std::move(cfg);
    sl.active_requests = 0;
    sl.num_modules     = loaded_mods;
    sl.vram_bytes      = total_vram;

    rebuild_module_mask_locked();
    sync_rank_tables_locked();

    std::fprintf(stderr,
        "[sybila][lora] Loaded adapter '%s' (slot=%d, uid=%llu, r=%d, alpha=%.1f, rslora=%d, scale=%.4f, modules=%d, %.2f MiB total)\n",
        sl.name.c_str(), free_slot, static_cast<unsigned long long>(sl.uid),
        sl.cfg.r, sl.cfg.lora_alpha, sl.cfg.use_rslora ? 1 : 0, sl.cfg.effective_scale(),
        sl.num_modules, static_cast<double>(sl.vram_bytes) / (1024.0 * 1024.0));
    return true;
}

bool LoraManager::unload_adapter(const std::string& name, std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    for (int s = 0; s < static_cast<int>(slots_.size()); ++s) {
        auto& sl = slots_[static_cast<size_t>(s)];
        if (sl.occupied && sl.name == name) {
            sl.unloading = true;
            if (sl.active_requests <= 0) {
                free_slot_locked(s);
                rebuild_module_mask_locked();
                sync_rank_tables_locked();
                std::fprintf(stderr, "[sybila][lora] Unloaded adapter '%s' (slot=%d freed immediately)\n",
                             name.c_str(), s);
            } else {
                std::fprintf(stderr, "[sybila][lora] Marked adapter '%s' (slot=%d) unloading (%d active reqs draining)\n",
                             name.c_str(), s, sl.active_requests);
            }
            return true;
        }
    }
    if (err) *err = "LoRA adapter '" + name + "' is not loaded";
    return false;
}

bool LoraManager::acquire_adapter(std::string_view name, int& out_slot_id, uint64_t& out_uid) {
    out_slot_id = -1;
    out_uid     = 0;
    if (name.empty()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    for (int s = 0; s < static_cast<int>(slots_.size()); ++s) {
        auto& sl = slots_[static_cast<size_t>(s)];
        if (sl.occupied && !sl.unloading && sl.name == name) {
            sl.active_requests += 1;
            out_slot_id = s;
            out_uid     = sl.uid;
            return true;
        }
    }
    return false;
}

void LoraManager::release_adapter(int slot_id, uint64_t uid) {
    if (slot_id < 0 || uid == 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (slot_id >= static_cast<int>(slots_.size())) return;
    auto& sl = slots_[static_cast<size_t>(slot_id)];
    if (!sl.occupied || sl.uid != uid) return;
    if (sl.active_requests > 0) sl.active_requests -= 1;
    if (sl.unloading && sl.active_requests == 0) {
        const std::string nm = sl.name;
        free_slot_locked(slot_id);
        rebuild_module_mask_locked();
        sync_rank_tables_locked();
        std::fprintf(stderr, "[sybila][lora] Drained & freed unloading adapter '%s' (slot=%d)\n",
                     nm.c_str(), slot_id);
    }
}

bool LoraManager::has_adapter(std::string_view name) const {
    return adapter_uid(name) != 0ULL;
}

uint64_t LoraManager::adapter_uid(std::string_view name) const {
    if (name.empty()) return 0ULL;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& sl : slots_) {
        if (sl.occupied && !sl.unloading && sl.name == name) return sl.uid;
    }
    return 0ULL;
}

std::vector<LoraAdapterInfo> LoraManager::list_adapters() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<LoraAdapterInfo> out;
    for (int s = 0; s < static_cast<int>(slots_.size()); ++s) {
        const auto& sl = slots_[static_cast<size_t>(s)];
        if (!sl.occupied) continue;
        LoraAdapterInfo info;
        info.name            = sl.name;
        info.path            = sl.path;
        info.slot_id         = s;
        info.uid             = sl.uid;
        info.rank            = sl.cfg.r;
        info.alpha           = sl.cfg.lora_alpha;
        info.scale           = sl.cfg.effective_scale();
        info.use_rslora      = sl.cfg.use_rslora;
        info.active_requests = sl.active_requests;
        info.num_modules     = sl.num_modules;
        info.vram_bytes      = sl.vram_bytes;
        info.unloading       = sl.unloading;
        info.target_modules  = sl.cfg.target_modules;
        out.push_back(std::move(info));
    }
    return out;
}

LoraRuntimeView LoraManager::runtime_view_for_rank(int rank, bool batch_has_lora) const noexcept {
    LoraRuntimeView v{};
    if (!initialized_ || !batch_has_lora || loaded_count_.load(std::memory_order_acquire) <= 0) {
        return v;
    }
    if (rank < 0 || rank >= static_cast<int>(ranks_.size())) return v;
    const auto& rt = ranks_[static_cast<size_t>(rank)];
    v.active          = true;
    v.max_slots       = max_loras_;
    v.max_rank        = max_rank_;
    v.tok_lora_slots  = rt.tok_lora_slots;
    v.tmp_f32         = rt.tmp_f32;
    v.slot_ranks_dev  = rt.slot_ranks_dev;
    v.slot_scales_dev = rt.slot_scales_dev;
    v.a_ptrs_table    = rt.a_ptrs_table.data();
    v.b_ptrs_table    = rt.b_ptrs_table.data();
    v.module_mask     = global_module_mask_.data();
    v.module_in_dim   = global_module_in_dim_.data();
    v.module_out_dim  = global_module_out_dim_.data();
    v.num_layers      = num_layers_;
    return v;
}

void LoraManager::upload_step_token_slots(int rank,
                                          const int32_t* host_tok_lora_slots,
                                          int num_tokens,
                                          hipStream_t stream) const {
    if (!initialized_ || !host_tok_lora_slots || num_tokens <= 0) return;
    if (rank < 0 || rank >= static_cast<int>(ranks_.size())) return;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    const auto& rt = ranks_[static_cast<size_t>(rank)];
    if (!rt.tok_lora_slots) return;
    const int n = std::min(num_tokens, max_toks_);
    (void)hipMemcpyAsync(rt.tok_lora_slots, host_tok_lora_slots,
                         static_cast<size_t>(n) * sizeof(int32_t),
                         hipMemcpyHostToDevice, stream);
#else
    (void)stream;
#endif
}

int LoraManager::merge_adapter_tensor_into_bf16_gpu(
    const std::string& adapter_dir,
    int layer,
    LoraTarget target,
    LoraShardMode shard_mode,
    int tp_rank,
    int tp_size,
    void* base_weight_bf16_dev,
    int out_dim_local,
    int in_dim_local,
    hipStream_t stream,
    std::string* err)
{
    if (adapter_dir.empty() || !base_weight_bf16_dev || out_dim_local <= 0 || in_dim_local <= 0) {
        return 0;
    }
    LoraAdapterConfig cfg;
    if (!load_peft_adapter_config_file(adapter_dir, cfg, err)) return -1;
    SafetensorsIndex ckpt;
    if (!ckpt.open(adapter_dir, err)) return -1;

    std::string a_name, b_name;
    for (const auto& [tname, _] : ckpt.tensors()) {
        const ParsedPeftTensorKey pk = parse_peft_tensor_name(tname);
        if (pk.valid && pk.layer == layer && pk.target == target) {
            if (pk.is_b) b_name = tname;
            else         a_name = tname;
        }
    }
    if (a_name.empty() || b_name.empty()) return 0;

    std::vector<uint16_t> bf16_a, bf16_b;
    int in_full = 0, out_full = 0;
    bool shape_ok = false;
    if (!load_and_prepare_lora_pair(ckpt, cfg, a_name, b_name,
                                    bf16_a, bf16_b, in_full, out_full, shape_ok, err)) {
        return -1;
    }
    if (!shape_ok) return 0;

    std::vector<uint16_t> local_a, local_b;
    slice_lora_a_for_tp(bf16_a.data(), cfg.r, in_full, shard_mode, tp_rank, tp_size, local_a);
    slice_lora_b_for_tp(bf16_b.data(), out_full, cfg.r, shard_mode, tp_rank, tp_size, local_b);
    if (static_cast<int>(local_a.size()) != cfg.r * in_dim_local ||
        static_cast<int>(local_b.size()) != out_dim_local * cfg.r) {
        return 0;
    }

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    void* dev_a = nullptr;
    void* dev_b = nullptr;
    const size_t ba = local_a.size() * sizeof(uint16_t);
    const size_t bb = local_b.size() * sizeof(uint16_t);
    if (hipMalloc(&dev_a, ba) != hipSuccess || hipMalloc(&dev_b, bb) != hipSuccess) {
        if (dev_a) (void)hipFree(dev_a);
        if (dev_b) (void)hipFree(dev_b);
        if (err) *err = "hipMalloc failed in merge_adapter_tensor_into_bf16_gpu";
        return -1;
    }
    (void)hipMemcpyAsync(dev_a, local_a.data(), ba, hipMemcpyHostToDevice, stream);
    (void)hipMemcpyAsync(dev_b, local_b.data(), bb, hipMemcpyHostToDevice, stream);
    sybila_lora_merge_bf16(base_weight_bf16_dev, dev_a, dev_b,
                           out_dim_local, in_dim_local, cfg.r, cfg.effective_scale(), stream);
    (void)hipStreamSynchronize(stream);
    (void)hipFree(dev_a);
    (void)hipFree(dev_b);
    return 1;
#else
    (void)stream;
    return 1;
#endif
}

} // namespace sybila
