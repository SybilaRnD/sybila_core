#pragma once

// ============================================================================
// sybila_core: Painless Dynamic Multi-LoRA (S-LoRA / Punica-Style, MIT)
//
// Design goals (strictly obeying RULES.md):
//   - Zero-conversion HuggingFace PEFT support (adapter_config.json +
//     adapter_model.safetensors, BF16/FP16/FP32, standard & rsLoRA).
//   - 4 painless ways to attach LoRAs:
//       1) CLI:       --lora coder=/path/to/lora  (or --lora /path/to/coder)
//       2) Auto-dir:  --lora-dir /path/to/loras
//       3) Profile:   "loras": {"coder": "..."}, "lora_dir": "..."
//       4) Hot-load:  POST /admin/lora/load, /unload, /list (0s downtime!)
//       + Bonus:      --lora-merge /path/to/lora (0.00% runtime overhead)
//   - Zero hot-path overhead when no LoRA is active in the current batch.
//   - Exact TP=1/2/4/8 linearity: 0 extra xGMI AllReduce on BOTH column- and
//     row-parallel projections!
//   - Monotonic 64-bit `lora_uid` mixed into RadixPrefixCache so adapters
//     NEVER alias each other's or the base model's KV prefixes even after
//     slot reuse via hot unload/load!
// ============================================================================

#include "sybila/config.hpp"
#include "sybila/runtime.hpp"
#include "sybila/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace sybila {

// Canonical projection targets across GenericTransformer, Qwen4, NemoChonk, DSV4.1
enum class LoraTarget : int32_t {
    kQProj      = 0,  // Column-parallel (or slice of fused QKV)
    kKProj      = 1,  // Column-parallel (or slice of fused QKV)
    kVProj      = 2,  // Column-parallel (or slice of fused QKV)
    kOProj      = 3,  // Row-parallel (A sharded along K, B replicated; added before AR!)
    kGateProj   = 4,  // Column-parallel (or slice of fused gate_up)
    kUpProj     = 5,  // Column-parallel (or slice of fused gate_up)
    kDownProj   = 6,  // Row-parallel (A sharded along K, B replicated; added before AR!)
    kQkvProj    = 7,  // Fused QKV (column-parallel)
    kGateUpProj = 8,  // Fused gate_up (column-parallel)
    kQAProj     = 9,  // MLA q_a_proj (replicated)
    kQBProj     = 10, // MLA q_b_proj (column-parallel)
    kKvAProj    = 11, // MLA kv_a_proj_with_mqa (replicated)
    kKvBProj    = 12, // MLA kv_b_proj (column-parallel)
    kCount      = 13
};

inline constexpr int kLoraTargetCount = static_cast<int>(LoraTarget::kCount);
inline constexpr int kMaxLoraSlots    = 32;
inline constexpr int kDefaultMaxLoras = 8;
inline constexpr int kDefaultMaxLoraRank = 64;

inline const char* lora_target_name(LoraTarget t) noexcept {
    switch (t) {
        case LoraTarget::kQProj:      return "q_proj";
        case LoraTarget::kKProj:      return "k_proj";
        case LoraTarget::kVProj:      return "v_proj";
        case LoraTarget::kOProj:      return "o_proj";
        case LoraTarget::kGateProj:   return "gate_proj";
        case LoraTarget::kUpProj:     return "up_proj";
        case LoraTarget::kDownProj:   return "down_proj";
        case LoraTarget::kQkvProj:    return "qkv_proj";
        case LoraTarget::kGateUpProj: return "gate_up_proj";
        case LoraTarget::kQAProj:     return "q_a_proj";
        case LoraTarget::kQBProj:     return "q_b_proj";
        case LoraTarget::kKvAProj:    return "kv_a_proj_with_mqa";
        case LoraTarget::kKvBProj:    return "kv_b_proj";
        default:                      return "unknown";
    }
}

enum class LoraShardMode : int32_t {
    kReplicated = 0, // A=[r, in], B=[out, r] replicated on every rank
    kColParallel = 1, // A=[r, in] replicated, B=[out/tp, r] row-sliced per tp_rank
    kRowParallel = 2  // A=[r, in/tp] col-sliced per tp_rank, B=[out, r] replicated
};

inline constexpr LoraShardMode lora_target_shard_mode(LoraTarget t) noexcept {
    switch (t) {
        case LoraTarget::kOProj:
        case LoraTarget::kDownProj:
            return LoraShardMode::kRowParallel;
        case LoraTarget::kQAProj:
        case LoraTarget::kKvAProj:
            return LoraShardMode::kReplicated;
        default:
            return LoraShardMode::kColParallel;
    }
}

// Parsed HuggingFace PEFT adapter_config.json
struct LoraAdapterConfig {
    std::string              peft_type = "LORA";
    int                      r         = 0;
    float                    lora_alpha = 0.0f;
    bool                     use_rslora = false;
    bool                     use_dora   = false;
    bool                     fan_in_fan_out = false;
    std::string              base_model_name;
    std::vector<std::string> target_modules;

    float effective_scale() const noexcept;
};

// Parsed tensor key from adapter_model.safetensors
struct ParsedPeftTensorKey {
    bool       valid    = false;
    int        layer    = -1;
    LoraTarget target   = LoraTarget::kCount;
    bool       is_b     = false; // false = lora_A, true = lora_B
};

// Pure-CPU testable parsing & naming utilities (0% GPU!)
bool is_valid_lora_name(std::string_view name) noexcept;
std::string derive_lora_name_from_path(std::string_view path);

// Splits "base_model:adapter_name" into (base, adapter). If no ':', adapter is empty.
bool split_model_lora_spec(std::string_view spec,
                           std::string& out_base,
                           std::string& out_lora);

// Parses CLI `--lora` value: either "name=/path/to/dir" or "/path/to/dir" (derives name).
bool parse_lora_cli_spec(std::string_view spec,
                         std::string& out_name,
                         std::string& out_path,
                         std::string* err = nullptr);

bool parse_peft_adapter_config_json(std::string_view json_text,
                                    LoraAdapterConfig& out,
                                    std::string* err = nullptr);

bool load_peft_adapter_config_file(const std::string& adapter_dir,
                                   LoraAdapterConfig& out,
                                   std::string* err = nullptr);

ParsedPeftTensorKey parse_peft_tensor_name(std::string_view tensor_name) noexcept;

// Scans `lora_dir` for immediate subdirectories containing `adapter_config.json`.
// Returns sorted pairs of (adapter_name, adapter_dir_path).
std::vector<std::pair<std::string, std::string>> discover_lora_adapters(const std::string& lora_dir);

// Pure-CPU BF16 RNE conversion helper for F32/F16/BF16 safetensors conversion
bool convert_tensor_bytes_to_bf16(const std::vector<uint8_t>& raw,
                                  DType dtype,
                                  std::vector<uint16_t>& out_bf16,
                                  std::string* err = nullptr);

// Pure-CPU TP-sharding slicer for LoRA A [r, in] / B [out, r] matrices
void slice_lora_a_for_tp(const uint16_t* full_a, int r, int in_dim,
                         LoraShardMode mode, int tp_rank, int tp_size,
                         std::vector<uint16_t>& out_a_local);

void slice_lora_b_for_tp(const uint16_t* full_b, int out_dim, int r,
                         LoraShardMode mode, int tp_rank, int tp_size,
                         std::vector<uint16_t>& out_b_local);

// Summary returned by GET /admin/lora/list & /v1/models
struct LoraAdapterInfo {
    std::string name;
    std::string path;
    int         slot_id         = -1;
    uint64_t    uid             = 0;
    int         rank            = 0;
    float       alpha           = 0.0f;
    float       scale           = 0.0f;
    bool        use_rslora      = false;
    int         active_requests = 0;
    int         num_modules     = 0;
    size_t      vram_bytes      = 0;
    bool        unloading       = false;
    std::vector<std::string> target_modules;
};

// Lightweight read-only per-step view passed to model forward_target_rank()!
// Zero overhead when `active == false` (single boolean branch per step/module!).
struct LoraRuntimeView {
    bool            active         = false;   // false -> 0 GPU kernel launches!
    int             max_slots      = 0;
    int             max_rank       = 0;
    const int32_t*  tok_lora_slots = nullptr; // [num_tokens] device array (-1 = base model)
    float*          tmp_f32        = nullptr; // [max_toks * max_rank] device scratch
    const int32_t*  slot_ranks_dev = nullptr; // [max_slots] device array
    const float*    slot_scales_dev = nullptr; // [max_slots] device array

    // Pointer-table accessor: per (layer, target) returns device array `const void* ptrs[max_slots]`
    // (nullptr when NO loaded adapter targets this (layer, target) -> O(1) instant skip!)
    const void* const* const* a_ptrs_table   = nullptr; // [num_layers * kLoraTargetCount] -> device ptr[max_slots]
    const void* const* const* b_ptrs_table   = nullptr; // [num_layers * kLoraTargetCount] -> device ptr[max_slots]
    const uint8_t*            module_mask    = nullptr; // [num_layers * kLoraTargetCount] host bitmask (1 = active)
    const int32_t*            module_in_dim  = nullptr; // [num_layers * kLoraTargetCount] expected local in_dim
    const int32_t*            module_out_dim = nullptr; // [num_layers * kLoraTargetCount] expected local out_dim
    int                       num_layers     = 0;

    bool has_module(int layer, LoraTarget target) const noexcept {
        if (!active || !module_mask || layer < 0 || layer >= num_layers) return false;
        const int idx = layer * kLoraTargetCount + static_cast<int>(target);
        return module_mask[idx] != 0u;
    }

    bool has_ffn_lora(int layer) const noexcept {
        return has_module(layer, LoraTarget::kGateUpProj) ||
               has_module(layer, LoraTarget::kGateProj) ||
               has_module(layer, LoraTarget::kUpProj) ||
               has_module(layer, LoraTarget::kDownProj);
    }

    // Convenience packed-QKV LoRA delta (handles fused qkv_proj OR separate q/k/v_proj in 0 overhead when inactive)
    void apply_packed_qkv(int layer,
                          const void* x_bf16,
                          void* qkv_out_bf16,
                          int32_t num_tokens,
                          int32_t hidden_size,
                          int32_t q_dim_local,
                          int32_t kv_dim_local,
                          hipStream_t stream) const noexcept
    {
        if (!active) return;
        const int32_t qkv_dim = q_dim_local + 2 * kv_dim_local;
        apply(layer, LoraTarget::kQkvProj, x_bf16, hidden_size, 0,
              qkv_out_bf16, qkv_dim, 0, num_tokens, hidden_size, qkv_dim, false, stream);
        apply(layer, LoraTarget::kQProj, x_bf16, hidden_size, 0,
              qkv_out_bf16, qkv_dim, 0, num_tokens, hidden_size, q_dim_local, false, stream);
        apply(layer, LoraTarget::kKProj, x_bf16, hidden_size, 0,
              qkv_out_bf16, qkv_dim, q_dim_local, num_tokens, hidden_size, kv_dim_local, false, stream);
        apply(layer, LoraTarget::kVProj, x_bf16, hidden_size, 0,
              qkv_out_bf16, qkv_dim, q_dim_local + kv_dim_local, num_tokens, hidden_size, kv_dim_local, false, stream);
    }

    // Convenience packed gate_up LoRA delta (handles fused gate_up_proj OR separate gate/up_proj)
    void apply_packed_gate_up(int layer,
                              const void* x_bf16,
                              void* gu_out_bf16,
                              int32_t num_tokens,
                              int32_t hidden_size,
                              int32_t inter_local,
                              hipStream_t stream) const noexcept
    {
        if (!active) return;
        const int32_t gu_dim = 2 * inter_local;
        apply(layer, LoraTarget::kGateUpProj, x_bf16, hidden_size, 0,
              gu_out_bf16, gu_dim, 0, num_tokens, hidden_size, gu_dim, false, stream);
        apply(layer, LoraTarget::kGateProj, x_bf16, hidden_size, 0,
              gu_out_bf16, gu_dim, 0, num_tokens, hidden_size, inter_local, false, stream);
        apply(layer, LoraTarget::kUpProj, x_bf16, hidden_size, 0,
              gu_out_bf16, gu_dim, inter_local, num_tokens, hidden_size, inter_local, false, stream);
    }

    // Applies `y_out[:, col_off : col_off + out_dim] += scale * (x[:, x_off : x_off + in_dim] @ A^T) @ B^T`
    // across a mixed batch of base + multi-LoRA tokens in 2 tiny GPU launches (0 launches if inactive!).
    void apply(int layer,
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
               hipStream_t stream) const noexcept;
};

// ============================================================================
// Multi-Rank Dynamic LoRA Manager (Hot-Load, Hot-Unload, Refcounted, HIPGraph-Safe)
// ============================================================================

class LoraManager {
public:
    LoraManager();
    ~LoraManager();
    LoraManager(const LoraManager&) = delete;
    LoraManager& operator=(const LoraManager&) = delete;

    // Initialize fixed-address slot tables on all active ranks (or CPU-only mode when `ctx == nullptr`!).
    bool init(GpuContext* ctx, int num_layers, int max_loras = kDefaultMaxLoras,
              int max_rank = kDefaultMaxLoraRank, int max_toks = 4096,
              int num_kv_heads = 0);
    void shutdown();

    bool     is_initialized()   const noexcept { return initialized_; }
    int      max_loras()        const noexcept { return max_loras_; }
    int      max_rank()         const noexcept { return max_rank_; }
    bool     has_any_loaded()   const noexcept { return loaded_count_.load(std::memory_order_acquire) > 0; }
    uint64_t topology_version() const noexcept { return topology_version_.load(std::memory_order_acquire); }

    // Hot-load a HF PEFT adapter directory into a free GPU slot (zero downtime!).
    // If an adapter with `name` is already loaded from the same path, succeeds idempotently.
    bool load_adapter(const std::string& name,
                      const std::string& adapter_dir,
                      std::string* err = nullptr);

    // Hot-unload an adapter by name. If requests are still using it, marks `unloading = true`
    // and frees GPU memory automatically as soon as the last request releases its ref!
    bool unload_adapter(const std::string& name, std::string* err = nullptr);

    // Acquire a refcounted lease on an adapter by name for an incoming request.
    // Returns true and writes `out_slot_id >= 0` and unique `out_uid > 0` if found & active.
    bool acquire_adapter(std::string_view name, int& out_slot_id, uint64_t& out_uid);
    void release_adapter(int slot_id, uint64_t uid);

    // Resolve name without acquiring a lease (e.g., for validation / gateway metadata / prefix lookup).
    bool     has_adapter(std::string_view name) const;
    uint64_t adapter_uid(std::string_view name) const;
    std::vector<LoraAdapterInfo> list_adapters() const;

    // Build per-rank runtime view for `forward_target_rank()` (fast O(1) copy!).
    LoraRuntimeView runtime_view_for_rank(int rank, bool batch_has_lora) const noexcept;

    // Upload per-token lora_slot_ids[0..num_tokens-1] onto `rank` (only called when batch_has_lora!).
    void upload_step_token_slots(int rank,
                                 const int32_t* host_tok_lora_slots,
                                 int num_tokens,
                                 hipStream_t stream) const;

    // Merge a single PEFT adapter's BF16 weights into a base weight buffer on GPU (`--lora-merge`).
    // Returns number of merged modules (>= 0), or -1 on error.
    static int merge_adapter_tensor_into_bf16_gpu(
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
        std::string* err = nullptr);

private:
    struct SlotState {
        bool              occupied        = false;
        bool              unloading       = false;
        uint64_t          uid             = 0;
        std::string       name;
        std::string       path;
        LoraAdapterConfig cfg;
        int               active_requests = 0;
        int               num_modules     = 0;
        size_t            vram_bytes      = 0;
        // Per-rank GPU allocations owned by this slot (freed cleanly on unload/shutdown)
        std::vector<void*> rank_gpu_allocs[kMaxTp];
        // Flat mask & local dims of [num_layers * kLoraTargetCount] for O(1) skip + OOB guard
        std::vector<uint8_t> populated_mask;
        std::vector<int32_t> populated_in_dim;
        std::vector<int32_t> populated_out_dim;
    };

    struct RankTables {
        int       device_id       = 0;
        int32_t*  tok_lora_slots  = nullptr; // [max_toks]
        float*    tmp_f32         = nullptr; // [max_toks * max_rank]
        int32_t*  slot_ranks_dev  = nullptr; // [max_slots]
        float*    slot_scales_dev = nullptr; // [max_slots]
        // Single contiguous device buffer of pointer arrays:
        // a_ptrs_pool: [num_layers * kLoraTargetCount * max_slots] const void*
        // b_ptrs_pool: [num_layers * kLoraTargetCount * max_slots] const void*
        const void** a_ptrs_pool  = nullptr;
        const void** b_ptrs_pool  = nullptr;
        // Host mirrors of pointer-to-slot-array per (layer, target)
        std::vector<const void* const*> a_ptrs_table;
        std::vector<const void* const*> b_ptrs_table;
        // Host mirrors of slot pointer entries for atomic upload
        std::vector<const void*>        h_a_ptrs;
        std::vector<const void*>        h_b_ptrs;
    };

    void free_slot_locked(int slot_id);
    void rebuild_module_mask_locked();
    void sync_rank_tables_locked();

    mutable std::mutex       mu_;
    GpuContext*              ctx_          = nullptr;
    bool                     initialized_  = false;
    int                      num_layers_   = 0;
    int                      num_kv_heads_ = 0;
    int                      max_loras_    = 0;
    int                      max_rank_     = 0;
    int                      max_toks_     = 0;
    int                      total_ranks_  = 0;
    uint64_t                 next_uid_     = 1;
    std::atomic<int>         loaded_count_{0};
    std::atomic<uint64_t>    topology_version_{0};
    std::vector<SlotState>   slots_;
    std::vector<uint8_t>     global_module_mask_;    // [num_layers * kLoraTargetCount]
    std::vector<int32_t>     global_module_in_dim_;  // [num_layers * kLoraTargetCount]
    std::vector<int32_t>     global_module_out_dim_; // [num_layers * kLoraTargetCount]
    std::vector<RankTables>  ranks_;
};

} // namespace sybila
