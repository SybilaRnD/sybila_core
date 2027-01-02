#pragma once

#include "sybila/config.hpp"
#include "sybila/runtime.hpp"
#include "sybila/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sybila {

struct LoraRuntimeView;

// ============================================================================
// Pluggable Zero-Overhead Model Architecture Interface (IModelArch)
//
// DESIGN MANDATE (#155):
//   - Virtual dispatch occurs ONLY at the model-step boundary (once per step
//     per rank, NEVER inside the per-layer loop or HIPGraph inner kernels!).
//   - Inside forward_target_rank / forward_mtp_rank, each model executes a
//     direct, zero-allocation loop calling libsybila_kernels.so C ABI ops!
//   - Adding a 4th/5th model family = 1 thin ~300 LOC subclass + registry entry!
// ============================================================================

struct ModelCapabilities {
    ModelFamily  family                    = ModelFamily::kUnknown;
    ResidualKind residual_kind             = ResidualKind::kStandard;
    SpecMode     spec_mode                 = SpecMode::kNone;
    bool         supports_wide_residual    = false;
    bool         supports_hyper_connection = false;
    bool         supports_recurrent_state  = false;
    bool         supports_mrope            = false;
    bool         supports_vision           = false;
    bool         supports_engram           = false;
    bool         supports_ple              = false;
    bool         supports_dual_stream      = true;
    bool         supports_track_a_cumask   = false;
    bool         has_sparse_attention      = false;
    int          sparse_budget             = 2048;        // 2048 (DSA/QSA), 512 (DSV4.1)
    int          default_spec_k            = 0;           // 3 (NemoChonk), 0 (Qwen4), 5 (DSV4.1)
    int          kv_block_size             = kKvBlockSize;// 64
    int          mtp_state_dim             = 0;           // 3072 (NemoChonk), 8192 (Qwen4), 5120 (DSV4.1)
    int          pp_act_dim                = 0;           // BF16/tok inter-stage width: 9216 (NemoChonk), 8192 (Qwen4), 20480 (DSV4.1)
    int          swa_replay_tokens         = 0;           // 0 (NemoChonk/Qwen4), 128 (DSV4.1)
};

struct TargetForwardArgs {
    int           num_reqs                = 0;
    int           num_tokens              = 0;
    int           qlen_uniform            = 1;     // >0 decode/verify, 0 varlen prefill
    int           max_ctx_len             = 0;     // includes 2*K sparse horizon on decode!
    int           prefill_mode            = 0;     // 0=decode/verify, 1=fresh prefill, 2=continue/resume
    bool          capture_h_for_spec      = false; // save final hidden / HC state for MTP / DSpark
    bool          run_lm_head             = true;
    int           lm_head_tok_offset      = 0;
    int           lm_head_num_toks        = 0;
    bool          use_mm_embeds           = false;
    bool          use_mrope               = false; // Qwen4 3D M-RoPE
    bool          use_rope_delta          = false; // Qwen4 decode rope_delta (+ QSA!)
    int           single_prefill_req_slot = 0;
    bool          output_full_logits      = false; // false=fused greedy argmax; true=FP32 local_logits_f32
    bool          graph_capture_mode      = false;
    int           pp_stage                = 0;     // Hybrid PP x TP stage index [0 .. ctx.pp_size - 1]
    void*         pp_in_dev               = nullptr; // stages 1..pp_size-1: [num_tokens, pp_act_dim] BF16 input
    void*         pp_out_dev              = nullptr; // stages 0..pp_size-2: [num_tokens, pp_act_dim] BF16 output
    const LoraRuntimeView* lora           = nullptr; // nullptr when no LoRA active in batch (0 overhead!)
    StageProfile* prof                    = nullptr;
};

struct MtpForwardArgs {
    int            num_reqs                = 0;
    int            num_tokens              = 0;
    const int32_t* next_ids_dev            = nullptr;
    const void*    h_in_dev                = nullptr; // [num_tokens, mtp_state_dim] BF16
    const int64_t* positions_dev           = nullptr;
    const int64_t* kv_slots_dev            = nullptr;
    const int32_t* tok_req_slot_dev        = nullptr;
    int            max_ctx_len             = 0;
    void*          h_out_dev               = nullptr; // [num_tokens, mtp_state_dim] BF16
    int32_t*       preds_out_dev           = nullptr;
    bool           use_mm_embeds           = false;
    bool           use_mrope               = false;
    bool           use_rope_delta          = false;
    int            single_prefill_req_slot = 0;
    bool           output_full_logits      = false;
    bool           select_nacc_rows        = false;   // BOTH greedy & stochastic MTP!
    int            select_mtp_k            = 0;
    bool           is_prefill              = false;   // explicit prefill flag (never guessed from num_tokens!)
    bool           graph_capture_mode      = false;
};

class IModelArch {
public:
    virtual ~IModelArch() = default;

    // Static architecture metadata & memory sizing (callable before GPU init!)
    virtual const ModelCapabilities& capabilities() const = 0;
    virtual size_t kv_bytes_per_token(const EngineConfig& cfg, const ModelManifest& m) const = 0;
    virtual size_t kv_bytes_per_block(const EngineConfig& cfg, const ModelManifest& m) const = 0;
    virtual size_t estimate_non_kv_vram_bytes(const EngineConfig& cfg, const ModelManifest& m) const = 0;
    virtual size_t extra_arena_bytes(const EngineConfig& cfg, const ModelManifest& m,
                                     int max_toks, int max_dec_toks) const = 0;

    // Zero-GPU checkpoint manifest verification (used by unit tests & boot checks)
    virtual bool verify_checkpoint_manifest(const SafetensorsIndex& ckpt,
                                            const ModelManifest& m) const = 0;

    // Lifecycle: weight loading, KV/recurrent state pool allocation, sleep/wake offload, teardown
    virtual bool load_weights(GpuContext& ctx, SafetensorsIndex& ckpt) = 0;
    virtual bool alloc_state_pools(GpuContext& ctx,
                                   int max_reqs,
                                   int max_blocks,
                                   int max_blocks_per_req,
                                   int prefix_cache_slots) = 0;
    virtual void free_state_pools(GpuContext& ctx) { (void)ctx; }
    virtual void free_resources(GpuContext& ctx) = 0;

    // Model Sleep / Wake weight offload (Level 1 = GPU->Host RAM backup + hipFree;
    // Level 2 = hipFree without host backup, wake reloads from SafetensorsIndex mmap).
    virtual bool sleep_weights(GpuContext& ctx, int level) {
        (void)ctx;
        (void)level;
        return false;
    }
    virtual bool wake_weights(GpuContext& ctx, SafetensorsIndex* ckpt_for_l2 = nullptr) {
        (void)ctx;
        (void)ckpt_for_l2;
        return false;
    }
    virtual bool weights_sleeping() const noexcept { return false; }

    // Per-rank GPU pointers owned by state pools (fixed addresses for Unified HIPGraph!)
    virtual int32_t* block_table_dev(int rank) const = 0;
    virtual int32_t* committed_slot_dev(int rank) const = 0;
    virtual int32_t* req_seq_lens_dev(int rank) const = 0;
    virtual void*    final_hidden_for_spec_dev(int rank) const = 0;
    virtual bool     is_spec_loaded() const = 0;

    // Hot-path model forward passes (invoked inside ctx.parallel_for_ranks)
    virtual void forward_target_rank(GpuContext& ctx, int rank, const TargetForwardArgs& args) = 0;
    virtual void forward_mtp_rank(GpuContext& ctx, int rank, const MtpForwardArgs& args) = 0;

    // Optional host-side per-step prep (e.g. DSV4.1 Engram CPU N-gram gather into fixed GPU
    // staging buffers BEFORE HIPGraph launch, so HIPGraph stays 100% sync-free & exact!).
    virtual bool needs_host_step_prep() const { return false; }
    virtual void prepare_host_step(GpuContext& ctx,
                                   const int32_t* input_ids,
                                   const int64_t* positions,
                                   const int32_t* tok_req_slots,
                                   int num_tokens,
                                   bool use_dec_streams,
                                   int target_stage = -1) {
        (void)ctx; (void)input_ids; (void)positions; (void)tok_req_slots;
        (void)num_tokens; (void)use_dec_streams; (void)target_stage;
    }

    // Recurrent state & PrefixCache boundary block operations (per rank)
    virtual void reset_req_recurrent_state_rank(GpuContext& ctx, int rank, int req_slot,
                                                hipStream_t stream) = 0;
    virtual void copy_kv_block_rank(GpuContext& ctx, int rank,
                                    int32_t src_phys_block, int32_t dst_phys_block,
                                    hipStream_t stream) = 0;
    virtual void snapshot_prefix_slot_rank(GpuContext& ctx, int rank,
                                           int req_slot, int pc_slot,
                                           int32_t boundary_src_block,
                                           int32_t boundary_dst_block,
                                           int boundary_pos,
                                           hipStream_t stream) = 0;
    virtual void restore_prefix_slot_rank(GpuContext& ctx, int rank,
                                          int pc_slot, int req_slot,
                                          int32_t boundary_src_block,
                                          int32_t boundary_dst_block,
                                          hipStream_t stream) = 0;

    // Optional /dev/shm ARC offload slice descriptors for a single physical KV block on `rank`
    virtual void get_block_offload_slices(int rank,
                                          int32_t phys_block,
                                          std::vector<void*>& ptrs,
                                          std::vector<size_t>& sizes) const {
        (void)rank; (void)phys_block;
        ptrs.clear();
        sizes.clear();
    }
};

// Factory implemented by @uni-models in src/models/model_registry.cpp
std::unique_ptr<IModelArch> create_model_arch(ModelFamily family);

} // namespace sybila
