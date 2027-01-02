#pragma once

#include "sybila/config.hpp"
#include "sybila/kv_cache.hpp"
#include "sybila/lora.hpp"
#include "sybila/metrics.hpp"
#include "sybila/mixed_batch.hpp"
#include "sybila/model_if.hpp"
#include "sybila/ngram_spec.hpp"
#include "sybila/runtime.hpp"
#include "sybila/sliding_k.hpp"
#include "sybila/spec_grammar.hpp"
#include "sybila/types.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace sybila {

class ITokenizer;

namespace grammar {
class GrammarMatcher;
class VocabIndex;
} // namespace grammar

// ============================================================================
// Pure-CPU Scheduler Policy Helpers (Priority+Aging, Preemption, Adaptive Chunk)
// Header-only inline so both scheduler.cpp and test_sybila_core_cpu.cpp share
// the exact same policy math with zero HIP dependency!
// ============================================================================
namespace scheduler_policy {

constexpr double kAgingStepSeconds = 5.0; // +1 effective priority per 5 seconds waited

struct WaitingJobMeta {
    int     base_priority = 0;
    size_t  prompt_len    = 0;
    double  wait_seconds  = 0.0;
    bool    is_preempted  = false;
    uint64_t submit_seq   = 0;
};

struct ActiveSlotMeta {
    int      slot_id   = -1;
    int      priority  = 0;
    bool     is_decode = false;
    uint64_t admit_seq = 0; // monotonically increasing admission sequence (higher = more recent)
};

inline int64_t effective_priority(int base_priority, double wait_seconds) noexcept {
    const double w = (wait_seconds > 0.0) ? wait_seconds : 0.0;
    const int64_t aging_boost = static_cast<int64_t>(w / kAgingStepSeconds);
    return static_cast<int64_t>(base_priority) + aging_boost;
}

// Returns true iff candidate `a` should be scheduled strictly before `b`.
inline bool prefer_waiting_job(const WaitingJobMeta& a, const WaitingJobMeta& b) noexcept {
    if (a.is_preempted != b.is_preempted) {
        return a.is_preempted;
    }
    const int64_t pa = effective_priority(a.base_priority, a.wait_seconds);
    const int64_t pb = effective_priority(b.base_priority, b.wait_seconds);
    if (pa != pb) {
        return pa > pb;
    }
    if (a.prompt_len != b.prompt_len) {
        return a.prompt_len < b.prompt_len; // shorter prompt wins (interactive SLA fast-lane)
    }
    return a.submit_seq < b.submit_seq;     // FIFO tie-breaker
}

inline size_t pick_next_waiting_index(const std::vector<WaitingJobMeta>& jobs) noexcept {
    if (jobs.empty()) return 0;
    size_t best = 0;
    for (size_t i = 1; i < jobs.size(); ++i) {
        if (prefer_waiting_job(jobs[i], jobs[best])) {
            best = i;
        }
    }
    return best;
}

// Selects the lowest-priority (tie-broken by most recently admitted, i.e., highest admit_seq)
// active slot OTHER than `requester_slot`, or -1 if no victim is available.
inline int select_preemption_victim(const std::vector<ActiveSlotMeta>& active,
                                    int requester_slot) noexcept {
    int      victim_slot = -1;
    int      victim_prio = 0;
    uint64_t victim_seq  = 0;
    for (const auto& s : active) {
        if (s.slot_id < 0 || s.slot_id == requester_slot) continue;
        if (victim_slot < 0 ||
            s.priority < victim_prio ||
            (s.priority == victim_prio && s.admit_seq > victim_seq)) {
            victim_slot = s.slot_id;
            victim_prio = s.priority;
            victim_seq  = s.admit_seq;
        }
    }
    return victim_slot;
}

// Build recompute token prefix [orig_prompt || already_generated] for seamless KV preemption resume.
// Prefilling this sequence up to its final token predicts token index `emitted_count` (the very
// next un-emitted token), guaranteeing zero duplicate emissions and zero lost tokens!
inline std::vector<int32_t> build_preemption_recompute_tokens(
    const std::vector<int32_t>& orig_prompt,
    const std::vector<int32_t>& generated_so_far,
    int max_seq_len)
{
    std::vector<int32_t> out;
    const size_t limit = (max_seq_len > 1) ? static_cast<size_t>(max_seq_len - 1) : 1ULL;
    const size_t want  = std::min(orig_prompt.size() + generated_so_far.size(), limit);
    out.reserve(want);
    for (int32_t t : orig_prompt) {
        if (out.size() >= want) break;
        out.push_back(t);
    }
    for (int32_t t : generated_so_far) {
        if (out.size() >= want) break;
        out.push_back(t);
    }
    return out;
}

inline int compute_adaptive_prefill_chunk(int configured_chunk_size,
                                          bool adaptive_enabled,
                                          bool has_active_decode_slots) noexcept {
    const int base = (configured_chunk_size > 0) ? configured_chunk_size : 512;
    if (adaptive_enabled && has_active_decode_slots) {
        return (base < 512) ? base : 512;
    }
    return base;
}

} // namespace scheduler_policy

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
    bool track_a_cumask   = false;
    int  pp_stage         = -1; // -1 = full pp_size==1 graph; 0..pp_size-1 = per-stage PP graph
    bool apply_logit_bias = false;
    bool skip_spec_draft  = false;
    bool has_lora         = false;

    bool operator==(const UnifiedGraphKey& o) const noexcept {
        return num_reqs == o.num_reqs &&
               spec_k == o.spec_k &&
               sparse_mode == o.sparse_mode &&
               use_rope_delta == o.use_rope_delta &&
               stochastic_mode == o.stochastic_mode &&
               track_a_cumask == o.track_a_cumask &&
               pp_stage == o.pp_stage &&
               apply_logit_bias == o.apply_logit_bias &&
               skip_spec_draft == o.skip_spec_draft &&
               has_lora == o.has_lora;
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
        h = (h << 1) ^ (k.apply_logit_bias ? 1ULL : 0ULL);
        h = (h << 1) ^ (k.skip_spec_draft ? 1ULL : 0ULL);
        h = (h << 1) ^ (k.has_lora ? 1ULL : 0ULL);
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
    void clear_lora_graphs(GpuContext& ctx);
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

    // Sleep / Wake GPU memory lifecycle (Level 1 = host RAM offload, Level 2 = free & reload from mmap)
    bool sleep(int level = 1);
    bool wake_up();
    bool is_sleeping() const noexcept { return sleep_level_.load(std::memory_order_acquire) != 0; }
    int  sleep_level() const noexcept { return sleep_level_.load(std::memory_order_acquire); }

    // Optional tokenizer attachment (used for grammar jump-forward byte->token encoding)
    void set_tokenizer(const ITokenizer* tok) noexcept { tokenizer_ = tok; }

    // Dynamic Multi-LoRA lifecycle (zero-downtime hot-load / hot-unload / list)
    bool load_lora(const std::string& name, const std::string& adapter_dir, std::string* err = nullptr);
    bool unload_lora(const std::string& name, std::string* err = nullptr);
    bool has_lora(std::string_view name) const;
    std::vector<LoraAdapterInfo> list_loras() const;
    const LoraManager& lora_manager() const noexcept { return lora_mgr_; }

    // Runtime Prometheus metrics registry
    const MetricsRegistry& metrics_registry() const noexcept { return metrics_reg_; }
    MetricsRegistry&       metrics_registry()       noexcept { return metrics_reg_; }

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
    MetricsRegistry                                    metrics_reg_;
    SlidingKController                                 sliding_k_;
    NgramSpecDrafter                                   ngram_drafter_;
    MixedBatchPlanner                                  mixed_planner_;
    LoraManager                                        lora_mgr_;
    uint64_t                                           last_lora_graph_ver_ = 0;
    const ITokenizer*                                  tokenizer_    = nullptr;
    std::atomic<int>                                   sleep_level_{0};
    std::atomic<bool>                                  sleep_draining_{false};
    mutable std::mutex                                 sleep_mu_;
    bool                                               scheduler_was_running_    = false;
    int                                                saved_max_reqs_           = 0;
    int                                                saved_max_blocks_         = 0;
    int                                                saved_max_blocks_per_req_ = 0;
    int                                                saved_eff_pc_slots_       = 0;
    RadixPrefixCache::Config                           saved_pc_cfg_{};
    std::vector<uint8_t>                               slot_bias_dirty_;
    std::vector<uint8_t>                               slot_bitmask_dirty_;
    bool                                               initialized_  = false;
    double                                             boot_seconds_ = 0.0;

    struct DecodeStepExtras {
        bool apply_bitmask    = false;
        bool per_row_bitmask  = false;
        bool apply_bias       = false;
        bool compute_logprobs = false;
        int  top_logprobs_k   = 0;
        bool skip_spec_draft  = false;
        int  draft_k          = -1; // -1 => same as spec_k; >= 0 => explicit next-step draft count
        bool has_lora         = false;
    };

    static std::unique_ptr<SchedulerImpl, SchedulerDeleter> create_scheduler(SybilaEngine& eng);
    bool is_scheduler_running() const noexcept;
    void drain_and_stop_scheduler();
    void populate_prompt_seen_bits(int req_slot, const std::vector<int32_t>& prompt);
    void upload_slot_sampling_desc(int req_slot, const SamplingParams& sp, uint64_t seed, uint64_t rng_step);
    void reset_slot_penalties(int req_slot);
    void commit_tokens_to_penalties(int req_slot, const std::vector<int32_t>& tokens);
    void reset_slot_bitmask(int req_slot, bool use_dec_stream = false);
    void update_slot_bitmask(int req_slot,
                             const grammar::GrammarMatcher& matcher,
                             const grammar::VocabIndex& vocab_idx,
                             bool use_dec_stream = false);
    void upload_per_row_bitmasks(const uint32_t* packed_bitmasks,
                                 int total_rows,
                                 bool use_dec_stream = false);
    void upload_slot_logit_bias(int req_slot, const std::vector<std::pair<int32_t, float>>& logit_bias);
    void snapshot_prefix_entry(int req_slot, int prefix_len, bool is_sys_anchor,
                               const std::vector<int32_t>& prompt,
                               const MultimodalInput* mm,
                               int pinned_entry_idx,
                               uint64_t lora_uid = 0);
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
                                     StageProfile* prof = nullptr,
                                     const DecodeStepExtras* extras = nullptr);

    // Per-stage decode/verify helpers for Hybrid PP x TP (pp_size > 1)
    void run_decode_stage_rank(int rank,
                               int stage,
                               int num_reqs,
                               int spec_k,
                               int max_step_ctx,
                               bool stochastic_mode,
                               bool use_rope_delta,
                               bool graph_capture,
                               StageProfile* prof = nullptr,
                               const DecodeStepExtras* extras = nullptr);

    void run_decode_verify_tail_rank(int rank,
                                     int num_reqs,
                                     int spec_k,
                                     int max_step_ctx,
                                     bool stochastic_mode,
                                     bool use_rope_delta,
                                     bool graph_capture,
                                     const DecodeStepExtras* extras = nullptr);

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
