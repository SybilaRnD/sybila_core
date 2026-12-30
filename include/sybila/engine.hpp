#pragma once

#include "sybila/config.hpp"
#include "sybila/kv_cache.hpp"
#include "sybila/model_if.hpp"
#include "sybila/runtime.hpp"
#include "sybila/types.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace sybila {

// ============================================================================
// Unified Single-HIPGraph Cache (Greedy & Stochastic, 2*K Sparse Horizon!)
// Implemented in src/engine/unified_graph.cpp
// ============================================================================

struct UnifiedGraphKey {
    int  num_reqs        = 0;
    int  spec_k          = 0;
    int  sparse_mode     = 0; // 0=none, 1=update_only (<=budget), 2=update_and_select (>budget)
    bool use_rope_delta  = false;
    bool stochastic_mode = false;
    bool track_a_cumask  = false;
    int  pp_stage        = -1; // -1 = full pp_size==1 graph; 0..pp_size-1 = per-stage PP graph

    bool operator==(const UnifiedGraphKey& o) const noexcept {
        return num_reqs == o.num_reqs &&
               spec_k == o.spec_k &&
               sparse_mode == o.sparse_mode &&
               use_rope_delta == o.use_rope_delta &&
               stochastic_mode == o.stochastic_mode &&
               track_a_cumask == o.track_a_cumask &&
               pp_stage == o.pp_stage;
    }
};

struct UnifiedGraphKeyHash {
    size_t operator()(const UnifiedGraphKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.num_reqs);
        h = (h << 8) ^ static_cast<uint64_t>(k.spec_k);
        h = (h << 4) ^ static_cast<uint64_t>(k.sparse_mode);
        h = (h << 1) ^ (k.use_rope_delta ? 1ULL : 0ULL);
        h = (h << 1) ^ (k.stochastic_mode ? 1ULL : 0ULL);
        h = (h << 1) ^ (k.track_a_cumask ? 1ULL : 0ULL);
        h = (h << 4) ^ static_cast<uint64_t>(k.pp_stage + 1);
        return static_cast<size_t>(splitmix64(h));
    }
};

// Pure helper: compute sparse_mode (fixes Q2/Q9 — NEVER skips indexer key updates!)
//   0 = model has no sparse attention
//   1 = update_only (max_step_ctx <= sparse_budget, exact dense causal bypass)
//   2 = update_and_select (max_step_ctx > sparse_budget)
inline int compute_sparse_mode(const ModelCapabilities& caps,
                               bool enable_short_bypass,
                               int max_step_ctx) noexcept
{
    if (!caps.has_sparse_attention) return 0;
    if (!enable_short_bypass) return 2;
    return (max_step_ctx > caps.sparse_budget) ? 2 : 1;
}

// Pure helper: compute worst-case step context length with 2*K sparse horizon (fixes Q9!)
inline int compute_max_step_ctx(int max_cur_seq_len, int spec_k) noexcept {
    const int k = (spec_k > 0) ? spec_k : 0;
    const int horizon = (k >= 2) ? (2 * k) : (k + 1);
    return max_cur_seq_len + horizon;
}

// Pure helper: compute tight-KV headroom (2 * qlen tokens ahead of current seq_len!)
inline int compute_tight_kv_target_len(int cur_seq_len, int spec_k, int max_seq_len) noexcept {
    const int qlen = (spec_k >= 0 ? spec_k : 0) + 1;
    const int target = cur_seq_len + 2 * qlen;
    return (target < max_seq_len) ? target : max_seq_len;
}

class UnifiedGraphCache {
public:
    UnifiedGraphCache();
    ~UnifiedGraphCache();
    UnifiedGraphCache(const UnifiedGraphCache&) = delete;
    UnifiedGraphCache& operator=(const UnifiedGraphCache&) = delete;

    // Captures (on first hit) and launches a multi-rank (or per-stage when key.pp_stage >= 0)
    // Unified HIPGraph for `key`.
    bool launch_or_capture(GpuContext& ctx,
                           const UnifiedGraphKey& key,
                           const std::function<void(int rank)>& record_rank_fn);

    // Pre-captures a graph (without launching) so wave-pipelined workers can invoke get_exec() directly!
    bool ensure_captured(GpuContext& ctx,
                         const UnifiedGraphKey& key,
                         const std::function<void(int rank)>& record_rank_fn);

    // Lock-free lookup of an already-captured per-rank hipGraphExec_t (returns nullptr if missing).
    void* get_exec_raw(const UnifiedGraphKey& key, int rank) const noexcept;

    void clear(GpuContext& ctx);
    size_t size() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// High-Level Unified SybilaEngine (Auto-Detects NemoChonk / Qwen4 / DSV4.1!)
// ============================================================================

class SybilaEngine {
public:
    SybilaEngine();
    ~SybilaEngine();
    SybilaEngine(const SybilaEngine&) = delete;
    SybilaEngine& operator=(const SybilaEngine&) = delete;

    // Auto-detects ModelFamily from cfg.model_dir, loads weights, allocates KV + recurrent pools,
    // initializes RadixPrefixCache, optional /dev/shm ARC offload, and UnifiedGraphCache!
    bool init(const EngineConfig& cfg);
    void shutdown();
    bool is_initialized() const noexcept { return initialized_; }

    // Runtime zero-reload knobs (for benchmark sweeps without reloading weights!)
    void set_spec_k(int k);
    void set_burst_steps(int burst);
    void set_hipgraph(bool enable);
    void set_dual_stream(bool enable);
    void set_profile_stages(bool enable);
    void clear_prefix_cache();

    // Synchronous batched generation
    GenerateResult generate_batch(
        const std::vector<std::vector<int32_t>>& prompts,
        int max_new_tokens,
        bool stop_on_eos = true,
        const TokenCallback& on_token = nullptr);

    // Synchronous single-prompt helper (supports MultimodalInput)
    GenerateResult generate_one(
        const std::vector<int32_t>& prompt,
        int max_new_tokens,
        bool stop_on_eos = true,
        const TokenCallback& on_token = nullptr,
        const MultimodalInput* mm = nullptr);

    // Iteration-level continuous batching scheduler (used by sybila_server!)
    // Non-blocking on_token MUST NOT touch sockets directly (SseTokenQueue in @uni-serve).
    void           start_scheduler();
    void           stop_scheduler();
    GenerateResult submit_and_wait(AsyncRequest req);

    const EngineConfig&      config()       const noexcept { return ctx_.cfg; }
    const ModelManifest&     manifest()     const noexcept { return ctx_.manifest; }
    const ModelCapabilities& capabilities() const noexcept;
    GpuContext&              gpu_ctx()            noexcept { return ctx_; }
    IModelArch*              model_arch()         noexcept { return arch_.get(); }
    EngineMetrics            metrics()      const;

private:
    friend class ContinuousScheduler;

    struct SchedulerImpl;
    struct SchedulerDeleter {
        void operator()(SchedulerImpl* p) const;
    };

    GpuContext                                         ctx_;
    std::unique_ptr<IModelArch>                        arch_;
    PagedKvPool                                        kv_pool_;
    RadixPrefixCache                                   prefix_cache_;
    ShmArcOffload                                      shm_arc_;
    UnifiedGraphCache                                  graphs_;
    std::unique_ptr<SchedulerImpl, SchedulerDeleter>   scheduler_;
    bool                                               initialized_  = false;
    double                                             boot_seconds_ = 0.0;

    static std::unique_ptr<SchedulerImpl, SchedulerDeleter> create_scheduler(SybilaEngine& eng);
    void populate_prompt_seen_bits(int req_slot, const std::vector<int32_t>& prompt);
    void upload_slot_sampling_desc(int req_slot, const SamplingParams& sp, uint64_t seed, uint64_t rng_step);
    void reset_slot_penalties(int req_slot);
    void snapshot_prefix_entry(int req_slot, int prefix_len, bool is_sys_anchor,
                               const std::vector<int32_t>& prompt,
                               const MultimodalInput* mm,
                               int pinned_entry_idx);
    bool restore_prefix_entry(int req_slot, const PrefixMatchResult& hit, int pinned_entry_idx);

    void upload_block_tables();
    bool evict_one_prefix_entry(int pinned_entry_idx = -1);
    bool ensure_req_kv_capacity(int req_slot, int target_len, int pinned_entry_idx = -1);

    // Core decode/verify step (both greedy & stochastic, HIPGraph-capturable!)
    void run_decode_verify_step_rank(int rank,
                                     int num_reqs,
                                     int spec_k,
                                     int max_step_ctx,
                                     bool stochastic_mode,
                                     bool use_rope_delta,
                                     bool graph_capture,
                                     StageProfile* prof = nullptr);

    // Per-stage decode/verify helpers for Hybrid PP x TP (pp_size > 1)
    void run_decode_stage_rank(int rank,
                               int stage,
                               int num_reqs,
                               int spec_k,
                               int max_step_ctx,
                               bool stochastic_mode,
                               bool use_rope_delta,
                               bool graph_capture,
                               StageProfile* prof = nullptr);

    void run_decode_verify_tail_rank(int rank,
                                     int num_reqs,
                                     int spec_k,
                                     int max_step_ctx,
                                     bool stochastic_mode,
                                     bool use_rope_delta,
                                     bool graph_capture);

    void broadcast_stage_control_from_last(int num_tokens,
                                           bool include_step_meta,
                                           bool use_dec_streams);

    GenerateResult generate_batch_impl(
        const std::vector<std::vector<int32_t>>& prompts,
        int max_new_tokens,
        bool stop_on_eos,
        const TokenCallback& on_token,
        const MultimodalInput* mm);
};

} // namespace sybila
