#pragma once

#include "sybila/config.hpp"
#include "sybila/ops.h"
#include "sybila/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#ifndef SYBILA_HIP_EVENT_FALLBACK
#define SYBILA_HIP_EVENT_FALLBACK
typedef struct ihipEvent_t* hipEvent_t;
#endif
#endif

namespace sybila {

// ============================================================================
// Dynamic librocblas.so.5 Wrapper (zero rocBLAS header dependency, pre-warmed!)
// ============================================================================

struct RocBlasHandle {
    void*       lib          = nullptr;
    void*       handle       = nullptr;
    hipStream_t bound_stream = nullptr;

    int  init(hipStream_t stream);
    void set_stream(hipStream_t stream);
    void destroy();

    // Row-major C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N] (FP32 accumulate)
    // Optional lda > 0 specifies A's row stride in BF16 elements (0 -> K) for strided slices!
    void gemm_bf16_nt(const void* A, const void* B, void* C,
                      int M, int N, int K, bool out_f32,
                      float alpha = 1.0f, float beta = 0.0f,
                      int lda = 0);
};

// ============================================================================
// Hardened Safetensors Loader (64-bit offsets, fstat, EINTR, overflow-safe!)
// Supports BF16, F32, F16, F8_E4M3, MXFP8-UE8M0, MXFP4-E2M1, NVFP4, U8/I8/I32/I64
// Usable in both pure-CPU manifest tests (0% GPU) and multi-rank GPU weight load!
// ============================================================================

struct SafetensorEntry {
    int                  shard_idx   = -1;
    uint64_t             file_offset = 0; // absolute byte offset inside shard file
    uint64_t             byte_size   = 0;
    DType                dtype       = DType::kUnknown;
    std::vector<int64_t> shape;

    int64_t numel() const noexcept {
        if (shape.empty()) return 0;
        int64_t n = 1;
        for (int64_t d : shape) {
            if (d < 0) return 0;
            n *= d;
        }
        return n;
    }
};

struct SafetensorShard {
    std::string path;
    int         fd        = -1;
    uint64_t    data_base = 0;
    uint64_t    file_size = 0;
};

class SafetensorsIndex {
public:
    SafetensorsIndex() = default;
    ~SafetensorsIndex();
    SafetensorsIndex(const SafetensorsIndex&) = delete;
    SafetensorsIndex& operator=(const SafetensorsIndex&) = delete;

    // Opens all safetensors shards in `model_dir` (auto-detects consolidated.safetensors.index.json,
    // model.safetensors.index.json, single model.safetensors, or directory scan).
    bool open(const std::string& model_dir, std::string* err = nullptr);
    void close_all();

    bool                   has(const std::string& name) const;
    const SafetensorEntry* find(const std::string& name) const;
    size_t                 num_tensors() const noexcept { return tensors_.size(); }
    size_t                 num_shards()  const noexcept { return shards_.size(); }
    const SafetensorShard* shard(int idx) const noexcept {
        return (idx >= 0 && static_cast<size_t>(idx) < shards_.size())
            ? &shards_[static_cast<size_t>(idx)] : nullptr;
    }

    const std::unordered_map<std::string, SafetensorEntry>& tensors() const noexcept {
        return tensors_;
    }

    // Overflow-safe, EINTR-safe, fstat-bounded pread of [rel_off .. rel_off + bytes) from tensor!
    bool read_slice(const std::string& name,
                    uint64_t rel_off,
                    uint64_t bytes,
                    void* dst,
                    std::string* err = nullptr) const;

    bool read_tensor_host(const std::string& name,
                          std::vector<uint8_t>& out,
                          std::string* err = nullptr) const;

    // Direct host->GPU helpers (available when compiled with HIP)
    bool load_tensor_gpu(const std::string& name, void* dev_ptr, uint64_t expected_bytes = 0) const;
    bool load_rows_gpu(const std::string& name,
                       int64_t row_start,
                       int64_t row_count,
                       void* dev_ptr) const;

    // CPU reference quantizer: BF16 [N, K] -> OCP MXFP8 (E4M3FN [N, K] + safe UE8M0 [N, K/32] in [0..254])
    static void quantize_bf16_to_mxfp8(
        const uint16_t* src_bf16,
        int64_t N,
        int64_t K,
        uint8_t* out_fp8_u8,
        uint8_t* out_scale_u8);

private:
    std::vector<SafetensorShard>                     shards_;
    std::unordered_map<std::string, SafetensorEntry> tensors_;
};

// ============================================================================
// Direct 1-Process UVA P2P xGMI Rank Buffers (64-bit Wrap-Free kRing64!)
// ============================================================================

struct XgmiRankBuffers {
    void*     b0      = nullptr; // finegrained [max_toks * xgmi_max_dim * 4]
    void*     b1      = nullptr;
    void*     b2      = nullptr;
    uint64_t* flags   = nullptr; // uncached [512] uint64 (0..255 AR/AG/argmax, 256..511 barrier)
    uint64_t* seq_cnt = nullptr; // [1] 64-bit GPU monotonic sequence counter
};

// ============================================================================
// Common Fixed-Address Per-Rank Scratch Arena (0 runtime hipMalloc, HIPGraph-safe!)
// Enforces kRingMaxToks=64, min 512 rows, 32 MiB indexer scratch, permanent req_slot draft_probs!
// ============================================================================

struct CommonScratchArena {
    void*  base         = nullptr;
    size_t total_bytes  = 0;
    int    max_toks     = 0; // >= max(max_batched_tokens, prefill_chunk_size, kRingMinRows)
    int    max_dec_toks = 0; // >= max(max_reqs * (kMaxSpecK + 1), kRingMinRows)
    int    max_reqs     = 0;
    int    hidden_size  = 0;
    int    mtp_state_dim = 0;

    // Step metadata (fixed addresses for Unified HIPGraph!)
    int32_t* step_input_ids      = nullptr; // [max_toks]
    int64_t* step_positions      = nullptr; // [max_toks]
    int64_t* step_kv_slots       = nullptr; // [max_toks]
    int32_t* step_tok_req_slot   = nullptr; // [max_toks]
    int32_t* step_req_slots      = nullptr; // [max_reqs]
    int32_t* step_q_start_loc    = nullptr; // [max_reqs + 1]
    int64_t* step_mrope_pos_3d   = nullptr; // [max_toks * 3] (Qwen4 3D M-RoPE)
    int64_t* step_rope_delta_dev = nullptr; // [max_toks] per-token M-RoPE/QSA delta (target + MTP extend)
    int64_t* mtp_rope_delta_dev  = nullptr; // [max_reqs] per-request M-RoPE/QSA delta (MTP draft steps)

    // Multimodal vision override & chunked prefill handoff
    void*    vis_embeds      = nullptr; // [max_toks + 1, hidden_size] BF16
    int32_t* vis_map         = nullptr; // [max_toks] int32
    void*    prefill_prev_h  = nullptr; // [max_reqs, mtp_state_dim] BF16
    void*    prefill_final_x = nullptr; // [max_reqs, hidden_size] BF16

    // Shared 32 MiB indexer scratch (DSA / QSA / MLA) + self-resetting router scratch/counter
    void*    indexer_scratch       = nullptr;
    size_t   indexer_scratch_bytes = 0;
    float*   router_logits_f32     = nullptr; // [max_dec_toks, 512] FP32 scratch for fused Router+down_proj
    int32_t* router_done_cnt       = nullptr; // [64] pre-zeroed, self-resetting per-layer atomic counters

    // Arch-specific carved sub-arena (sized via IModelArch::extra_arena_bytes)
    void*    arch_scratch       = nullptr;
    size_t   arch_scratch_bytes = 0;

    // LM-Head & Speculative Decoding (MTP / DSpark)
    uint64_t* lm_row_best        = nullptr; // [max_dec_toks] uint64 (pre-zeroed)
    int32_t*  pred_tokens        = nullptr; // [max_dec_toks] int32
    void*     mtp_h_a            = nullptr; // [max_toks, mtp_state_dim] BF16
    void*     mtp_h_b            = nullptr; // [max_toks, mtp_state_dim] BF16
    void*     mtp_cur_h          = nullptr; // [max_reqs, mtp_state_dim] BF16
    void*     mtp_saved_target_h = nullptr; // [max_toks, mtp_state_dim] BF16
    int32_t*  mtp_ext_ids        = nullptr; // [max_toks] int32
    int64_t*  mtp_ext_pos        = nullptr; // [max_toks] int64
    int64_t*  mtp_ext_kv_slots   = nullptr; // [max_toks] int64
    int32_t*  mtp_ext_preds      = nullptr; // [max_toks] int32
    int32_t*  mtp_cur_ids        = nullptr; // [max_reqs] int32
    int64_t*  mtp_cur_pos        = nullptr; // [max_reqs] int64
    int64_t*  mtp_cur_kv_slots   = nullptr; // [max_reqs] int64
    int32_t*  mtp_step_preds     = nullptr; // [max_reqs] int32
    int32_t*  draft_tokens       = nullptr; // [max_reqs * kMaxSpecK] int32
    int32_t*  next_anchor_ids    = nullptr; // [max_reqs] int32
    int32_t*  emitted_ids        = nullptr; // [max_dec_toks] int32
    int32_t*  num_accepted       = nullptr; // [max_reqs] int32

    // Host-pinned zero-copy burst ring buffer (64-bit seq!, allocated on last_stage_root())
    int32_t*  pinned_ring_toks = nullptr; // [kRingDepth, max_reqs, kMaxSpecK + 1]
    int32_t*  pinned_ring_nacc = nullptr; // [kRingDepth, max_reqs]
    uint64_t* pinned_ring_seq  = nullptr; // [1] 64-bit host-pinned release counter
    uint32_t* device_stop_flag = nullptr; // [1] sticky EOS latch
    uint64_t* dev_ring_seq     = nullptr; // [1] 64-bit monotonic GPU counter
    int32_t*  pinned_eos_ids   = nullptr; // [16] int32

    // Hybrid PP x TP inter-stage UVA P2P activation handoff buffers (nullptr / 0 B when pp_size == 1!)
    void*     pp_act_in        = nullptr; // finegrained UVA [max_toks, pp_act_dim] BF16 (stages 1..pp-1)
    void*     pp_act_out       = nullptr; // [max_toks, pp_act_dim] BF16 (stages 0..pp-2)
    int       pp_act_dim       = 0;       // caps.pp_act_dim or manifest.pp_activation_dim()
    int32_t*  pinned_mb_drafts = nullptr; // host-pinned [pp_size, max_reqs, kMaxSpecK] (last_stage_root, pp>1)

    // Unified GPU Sampling, Penalty Tracking & Permanent req_slot Speculative Verification
    float*                  local_logits_f32      = nullptr; // ALL ranks finegrained UVA: [max_dec_toks, vocab_local]
    float*                  full_logits_f32       = nullptr; // Rank 0: [max_dec_toks, vocab_size]
    float*                  draft_probs_f32       = nullptr; // Rank 0: [max_reqs, kMaxSpecK, vocab_size] (req_slot indexed!)
    uint32_t*               prompt_seen_bits      = nullptr; // Rank 0: [max_reqs, prompt_seen_words]
    uint16_t*               gen_token_counts      = nullptr; // Rank 0: [max_reqs, vocab_size]
    int32_t*                sampling_argmax       = nullptr; // Rank 0: [max_dec_toks]
    SybilaSlotSamplingDesc* sampling_descs        = nullptr; // Rank 0: [max_reqs]
    int32_t*                sampling_emitted_ids  = nullptr; // Rank 0 finegrained UVA: [max_dec_toks]
    int32_t*                sampling_num_accepted = nullptr; // Rank 0 finegrained UVA: [max_reqs]
    int32_t*                sampling_draft_preds  = nullptr; // Rank 0 finegrained UVA: [max_reqs]

    // Constrained Decoding Bitmask, Logit Bias & Logprobs Staging (last_stage_root / Rank 0)
    // Allocated in GpuContext::alloc_root_staging_buffers(), freed cleanly in shutdown() & sleep()!
    void*     root_staging_base      = nullptr; // contiguous device block owning the 8 pointers below
    int       bitmask_words          = 0;       // (vocab_size + 31) / 32
    uint32_t* vocab_bitmask_dev      = nullptr; // [max_reqs * bitmask_words], init all-0xFFFFFFFFu
    uint32_t* vocab_bitmask_host     = nullptr; // host-pinned mirror [max_reqs * bitmask_words]
    int32_t*  logit_bias_ids_dev     = nullptr; // [max_reqs * 256]
    float*    logit_bias_vals_dev    = nullptr; // [max_reqs * 256]
    int32_t*  logit_bias_counts_dev  = nullptr; // [max_reqs]
    int32_t*  logprob_chosen_ids_dev = nullptr; // [max_dec_toks]
    float*    chosen_logprobs_dev    = nullptr; // [max_dec_toks]
    int32_t*  top_logprob_ids_dev    = nullptr; // [max_dec_toks * 20]
    float*    top_logprob_vals_dev   = nullptr; // [max_dec_toks * 20]
};

// ============================================================================
// Double-Buffered Pinned Host Staging Ring for Async Chunked Prefill
// (2 slots allocated via hipHostMalloc in GpuContext::init, freed in shutdown;
//  per-slot hipEvent_t synced ONLY on wrap-around -> 0 CPU-GPU bubbles & 0 heap allocs!)
// ============================================================================

struct PrefillStageSlot {
    int32_t* ids         = nullptr; // [capacity] token IDs
    int64_t* pos         = nullptr; // [capacity] token positions
    int64_t* kv_slots    = nullptr; // [capacity] physical KV slots
    int32_t* treq        = nullptr; // [capacity] per-token req_slot
    int64_t* deltas      = nullptr; // [capacity] per-token M-RoPE/QSA delta
    int32_t* lora        = nullptr; // [capacity] per-token LoRA slot
    int32_t* req_slot    = nullptr; // [1]
    int32_t* q_start_loc = nullptr; // [2]
    int32_t* cslot       = nullptr; // [1]
    int64_t* bridge_pos  = nullptr; // [1]
    int64_t* bridge_kv   = nullptr; // [1]
    int32_t* pf_len      = nullptr; // [1]
};

struct PrefillStagingRing {
    static constexpr int kNumSlots = 2;

    void*                raw_pinned               = nullptr;
    std::vector<uint8_t> fallback_mem;
    bool                 is_pinned                = false;
    int                  capacity                 = 0;
    int                  next_slot                = 0;
    int32_t*             tok0                     = nullptr; // [1] pinned D2H scalar for first token
    bool                 in_flight[kNumSlots]     = {};
    PrefillStageSlot     slots[kNumSlots]         = {};
    hipEvent_t           done_ev[kNumSlots][kMaxTp] = {};
};

// Pinned host mirror for incremental dirty-row async KV block-table uploads
struct PinnedBlockTableStaging {
    int32_t*             pinned_table       = nullptr; // [max_reqs * max_blocks_per_req]
    std::vector<int32_t> fallback_table;               // fallback only if hipHostMalloc fails
    bool                 is_pinned          = false;
    int                  max_reqs           = 0;
    int                  max_blocks_per_req = 0;
    bool                 full_sync_needed   = true;
    bool                 ev_recorded        = false;
    hipEvent_t           upload_ev[kMaxTp]  = {};
    std::vector<int>     last_ev_lo;                   // [max_reqs] in-flight pinned read range lo
    std::vector<int>     last_ev_hi;                   // [max_reqs] in-flight pinned read range hi
};

// ============================================================================
// 1-Process Multi-Topology (TP1/2/4/8) UVA P2P GPU Runtime Context
// ============================================================================

struct GpuContext {
    static constexpr int max_logit_bias_per_req = 256;
    static constexpr int max_top_logprobs       = 20;

    EngineConfig  cfg;
    ModelManifest manifest;
    int           tp_size     = 2; // intra-stage tensor parallel degree
    int           pp_size     = 1; // pipeline parallel stages (1 = pure-TP zero-overhead fast path)
    int           total_ranks = 2; // pp_size * tp_size <= kMaxTp

    // Primary + Aux + DMA streams per global rank
    hipStream_t main_streams[kMaxTp] = {};
    hipStream_t aux_streams[kMaxTp]  = {};
    hipStream_t dma_streams[kMaxTp]  = {};

    // Optional Track-A-v2 CU-masked decode-only streams (disjoint CUs, zero cross-stream stalls!)
    hipStream_t main_dec_streams[kMaxTp] = {};
    hipStream_t mhc_dec_streams[kMaxTp]  = {};
    hipStream_t aux_dec_streams[kMaxTp]  = {};
    bool        track_a_streams_ready    = false;

    // Intra-step & cross-rank synchronization events
    hipEvent_t aux_fork_ev[kMaxTp]                  = {};
    hipEvent_t aux_join_ev[kMaxTp]                  = {};
    hipEvent_t aux_fork_ev_ring[kMaxTp][64]         = {};
    hipEvent_t aux_join_ev_ring[kMaxTp][64]         = {};
    hipEvent_t logits_done_ev[kMaxTp][kMaxSpecK + 2] = {};
    hipEvent_t sample_done_ev[kMaxSpecK + 2]        = {};
    // Hybrid PP x TP inter-stage events (created only when pp_size > 1)
    hipEvent_t pp_handoff_ev[kMaxTp]                = {};
    hipEvent_t pp_stage_done_ev[kMaxTp]             = {};

    RocBlasHandle      rocblas[kMaxTp];
    XgmiRankBuffers    xgmi[kMaxTp];
    SybilaXgmiPeers    xgmi_peers[kMaxTp]; // per-stage independent tp_size-wide xGMI peer tables!
    SybilaLogitsPeers  logits_peers = {};  // last-stage tp_size-wide UVA logits peer table!
    CommonScratchArena arena[kMaxTp];
    PrefillStagingRing      pf_staging;
    PinnedBlockTableStaging bt_staging;
    LayerDumpConfig    dump_cfg;

    GpuContext();
    ~GpuContext();
    GpuContext(const GpuContext&) = delete;
    GpuContext& operator=(const GpuContext&) = delete;

    // Stage/TP rank mapping helpers
    int  stage_of(int rank) const noexcept { return stage_of_rank(rank, tp_size); }
    int  tp_rank_of(int rank) const noexcept { return sybila::tp_rank_of(rank, tp_size); }
    int  global_rank(int stage, int tp_rank) const noexcept { return global_rank_of(stage, tp_rank, tp_size); }
    int  first_stage_root() const noexcept { return 0; }
    int  last_stage_root() const noexcept { return (pp_size > 1) ? ((pp_size - 1) * tp_size) : 0; }
    bool is_first_stage(int rank) const noexcept { return stage_of(rank) == 0; }
    bool is_last_stage(int rank) const noexcept { return stage_of(rank) == (pp_size - 1); }
    bool is_pp_enabled() const noexcept { return pp_size > 1; }
    hipStream_t decode_stream(int rank, bool use_dec = true) const noexcept {
        return (use_dec && cfg.enable_track_a_cumask && track_a_streams_ready && main_dec_streams[rank])
            ? main_dec_streams[rank]
            : main_streams[rank];
    }

    // Initializes PP x TP worker threads (NUMA-pinned spin workers), all-pairs P2P UVA, per-stage
    // Direct-Link xGMI topology, optional Track-A-v2 CU-mask streams, rocBLAS warmup, and arenas.
    bool init(const EngineConfig& config,
              const ModelManifest& manifest_in,
              int mtp_state_dim,
              size_t extra_arch_arena_bytes,
              int pp_act_dim = 0);

    void shutdown();

    // Allocate / free last_stage_root (Rank 0) bitmask, logit_bias, and logprobs staging buffers.
    // Idempotent: called automatically in init()/shutdown() and by SybilaEngine::sleep()/wake_up().
    bool alloc_root_staging_buffers();
    void free_root_staging_buffers();

    // Double-buffered pinned prefill staging ring acquisition / tracking
    int  acquire_prefill_stage_slot();
    void mark_prefill_stage_submitted(int slot) noexcept;
    void reset_prefill_stage_in_flight() noexcept;

    // Pinned host mirror for dirty-row async KV block-table uploads
    bool init_block_table_staging(int max_reqs, int max_blocks_per_req);
    void free_block_table_staging();

    void parallel_for_ranks(const std::function<void(int rank)>& fn);
    void parallel_for_stage(int stage, const std::function<void(int rank)>& fn);
    void barrier_ranks();

    // Direct 1-process UVA P2P activation handoff from `src_stage` -> `dst_stage` across all `tp_size`
    // parallel links (100% async GPU-side via hipMemcpyPeerAsync + pp_handoff_ev, 0 host sync!).
    // If `wait_dst_consumed == true`, waits on `pp_stage_done_ev[dst_rank]` first (micro-batch WAR guard!).
    bool handoff_stage_activation(int src_stage,
                                  int dst_stage,
                                  int num_tokens,
                                  bool wait_dst_consumed = false,
                                  bool use_dec_streams = false);

    bool handoff_stage_activation_bytes(int src_stage,
                                        int dst_stage,
                                        size_t bytes,
                                        const void* const* src_ptrs = nullptr,
                                        void* const* dst_ptrs = nullptr,
                                        bool wait_dst_consumed = false,
                                        bool use_dec_streams = false);

    // Returns ALL writer streams on `rank` (default rank 0; or last_stage_root for PP) so
    // ShmArcOffload WAR guards NEVER miss Track-A streams!
    int collect_rank0_writer_streams(hipStream_t out_streams[4]) const noexcept;
    int collect_rank_writer_streams(int rank, hipStream_t out_streams[4]) const noexcept;

    size_t device_total_vram_bytes(int rank = 0) const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace sybila
