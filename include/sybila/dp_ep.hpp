#pragma once

// ============================================================================
// sybila_core: Attn-DP + MoE-EP Topology, Step Coordinator & Prefix Router
//
// Pure C++20, 0% HIP dependency, zero-overhead fast path when dp_size == 1.
//
// Unlocks DP=8+EP=8, DP=4xTP=2+EP=8 (DSV4.1) and DP=4+EP=4 (NemoChonk):
//   - DpEpTopology    : validates (dp_size, tp_size, ep_size, pp_size), maps
//                       rank -> (dp_group, tp_rank_in_dp, ep_rank), computes
//                       exact ExpertRange & KV capacity multiplier (dp_size x).
//   - DpEpStepSync    : thread-safe step coordinator & barrier across dp_size
//                       DP groups with dummy-step MoE participation for idle
//                       DP groups and chunked-prefill vs decode alignment.
//   - DpPrefixRouter  : FNV-1a + Rendezvous (HRW) prefix-aware router with
//                       bounded load-imbalance cap and KV-pressure spillover.
//   - A2A Helpers     : exact overflow-safe UVA P2P scratch sizing & metadata
//                       packing matching generic/ and cdna/ xgmi_alltoall.hip.
// ============================================================================

#include "sybila/config.hpp"
#include "sybila/types.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace sybila {

// ============================================================================
// 1. UVA P2P All-to-All Metadata Packing, Expert Owner & Scratch Sizing
// ============================================================================

// Exact bit-layout of recv_src_meta[idx] (uint64_t) shared with xgmi_alltoall.hip:
//   bits [31: 0] : src_tok  (uint32_t)
//   bits [47:32] : src_k    (uint16_t)
//   bits [63:48] : src_rank (uint16_t)
inline constexpr uint64_t pack_a2a_src_meta(
    int32_t src_rank,
    int32_t src_tok,
    int32_t src_k) noexcept
{
    return (static_cast<uint64_t>(static_cast<uint16_t>(src_rank)) << 48) |
           (static_cast<uint64_t>(static_cast<uint16_t>(src_k)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(src_tok));
}

inline constexpr int32_t unpack_a2a_src_rank(uint64_t meta) noexcept {
    return static_cast<int32_t>((meta >> 48) & 0xFFFFULL);
}

inline constexpr int32_t unpack_a2a_src_k(uint64_t meta) noexcept {
    return static_cast<int32_t>((meta >> 32) & 0xFFFFULL);
}

inline constexpr int32_t unpack_a2a_src_tok(uint64_t meta) noexcept {
    return static_cast<int32_t>(meta & 0xFFFFFFFFULL);
}

// Exact inverse of ep_expert_range(num_experts, ep_size, ep_rank):
// maps a global expert id to (ep_rank, local_eid), or (-1, -1) if out of range.
struct ExpertOwner {
    int32_t ep_rank   = -1;
    int32_t local_eid = -1;

    constexpr bool valid() const noexcept { return ep_rank >= 0 && local_eid >= 0; }
};

inline constexpr ExpertOwner ep_expert_owner(
    int32_t global_eid,
    int32_t num_experts,
    int32_t ep_size) noexcept
{
    if (global_eid < 0 || num_experts <= 0 || global_eid >= num_experts) {
        return {-1, -1};
    }
    if (ep_size <= 1) {
        return {0, global_eid};
    }
    const int32_t base  = num_experts / ep_size;
    const int32_t rem   = num_experts % ep_size;
    const int32_t split = rem * (base + 1);
    if (global_eid < split) {
        const int32_t stride = base + 1;
        const int32_t r      = global_eid / stride;
        return {r, global_eid - r * stride};
    }
    if (base <= 0) {
        return {-1, -1};
    }
    const int32_t off = global_eid - split;
    const int32_t r   = rem + (off / base);
    return {r, off - (r - rem) * base};
}

// 256-byte-aligned byte offsets inside each rank's finegrained UVA P2P A2A buffer.
// Must match the device-side layout in src/kernels/{generic/comm,arch/cdna/hip}/xgmi_alltoall.hip.
struct XgmiA2aScratchLayout {
    static constexpr size_t kAlignBytes      = 256ULL;
    static constexpr size_t kPrivHeaderBytes = 1024ULL;

    size_t priv_hdr_off      = 0; // [1024 B] rank-private CTA scratch header
    size_t dispatch_x_off    = 0; // [world_size * max_tokens_per_dp * topk, hidden_size] BF16
    size_t dispatch_eid_off  = 0; // [world_size * max_tokens_per_dp * topk] int32
    size_t dispatch_wt_off   = 0; // [world_size * max_tokens_per_dp * topk] float
    size_t dispatch_meta_off = 0; // [world_size * max_tokens_per_dp * topk] uint64
    size_t combine_x_off     = 0; // [max_tokens_per_dp * topk, hidden_size] BF16
    size_t total_bytes       = 0;

    constexpr bool valid() const noexcept { return total_bytes > 0; }
};

inline XgmiA2aScratchLayout compute_xgmi_a2a_scratch_layout(
    int32_t max_tokens_per_dp,
    int32_t hidden_size,
    int32_t topk,
    int32_t world_size) noexcept
{
    auto checked_mul = [](size_t a, size_t b, size_t& out) noexcept -> bool {
        if (a == 0 || b == 0) { out = 0; return true; }
        if (a > (std::numeric_limits<size_t>::max() / b)) return false;
        out = a * b;
        return true;
    };
    auto checked_add = [](size_t a, size_t b, size_t& out) noexcept -> bool {
        if (a > std::numeric_limits<size_t>::max() - b) return false;
        out = a + b;
        return true;
    };
    auto checked_align = [&](size_t n, size_t align, size_t& out) noexcept -> bool {
        size_t tmp = 0;
        if (!checked_add(n, align - 1, tmp)) return false;
        out = tmp & ~(align - 1);
        return true;
    };

    XgmiA2aScratchLayout lay{};
    if (max_tokens_per_dp <= 0 || hidden_size <= 0 || topk <= 0 ||
        world_size <= 0 || world_size > kMaxTp) {
        return lay;
    }

    size_t local_slots = 0, max_recv = 0;
    size_t disp_x_elems = 0, disp_x_raw = 0, disp_x_sz = 0;
    size_t disp_eid_raw = 0, disp_eid_sz = 0;
    size_t disp_wt_raw  = 0, disp_wt_sz  = 0;
    size_t disp_m_raw   = 0, disp_m_sz   = 0;
    size_t comb_x_elems = 0, comb_x_raw = 0, comb_x_sz = 0;

    if (!checked_mul(static_cast<size_t>(max_tokens_per_dp), static_cast<size_t>(topk), local_slots) ||
        !checked_mul(local_slots, static_cast<size_t>(world_size), max_recv) ||
        !checked_mul(max_recv, static_cast<size_t>(hidden_size), disp_x_elems) ||
        !checked_mul(disp_x_elems, sizeof(uint16_t), disp_x_raw) ||
        !checked_align(disp_x_raw, XgmiA2aScratchLayout::kAlignBytes, disp_x_sz) ||
        !checked_mul(max_recv, sizeof(int32_t), disp_eid_raw) ||
        !checked_align(disp_eid_raw, XgmiA2aScratchLayout::kAlignBytes, disp_eid_sz) ||
        !checked_mul(max_recv, sizeof(float), disp_wt_raw) ||
        !checked_align(disp_wt_raw, XgmiA2aScratchLayout::kAlignBytes, disp_wt_sz) ||
        !checked_mul(max_recv, sizeof(uint64_t), disp_m_raw) ||
        !checked_align(disp_m_raw, XgmiA2aScratchLayout::kAlignBytes, disp_m_sz) ||
        !checked_mul(local_slots, static_cast<size_t>(hidden_size), comb_x_elems) ||
        !checked_mul(comb_x_elems, sizeof(uint16_t), comb_x_raw) ||
        !checked_align(comb_x_raw, XgmiA2aScratchLayout::kAlignBytes, comb_x_sz)) {
        return lay;
    }

    size_t cur = 0;
    lay.priv_hdr_off = cur;
    if (!checked_add(cur, XgmiA2aScratchLayout::kPrivHeaderBytes, cur)) return {};
    lay.dispatch_x_off = cur;
    if (!checked_add(cur, disp_x_sz, cur)) return {};
    lay.dispatch_eid_off = cur;
    if (!checked_add(cur, disp_eid_sz, cur)) return {};
    lay.dispatch_wt_off = cur;
    if (!checked_add(cur, disp_wt_sz, cur)) return {};
    lay.dispatch_meta_off = cur;
    if (!checked_add(cur, disp_m_sz, cur)) return {};
    lay.combine_x_off = cur;
    if (!checked_add(cur, comb_x_sz, cur)) return {};
    lay.total_bytes = cur;
    return lay;
}

// Exact finegrained UVA P2P scratch bytes required per rank for A2A dispatch + combine.
// Overflow-safe; returns 0 on invalid arguments or integer overflow.
inline size_t xgmi_a2a_scratch_bytes(
    int32_t max_tokens_per_dp,
    int32_t hidden_size,
    int32_t topk,
    int32_t world_size) noexcept
{
    return compute_xgmi_a2a_scratch_layout(max_tokens_per_dp, hidden_size, topk, world_size).total_bytes;
}

// ============================================================================
// 2. DpEpTopology: Rank Mapping, Expert Partitioning & KV Pool Scaling
// ============================================================================

struct DpEpRankMapping {
    int global_rank   = 0;
    int dp_group      = 0; // 0 .. dp_size - 1
    int tp_rank_in_dp = 0; // 0 .. tp_size - 1
    int ep_rank       = 0; // 0 .. ep_size - 1
    int pp_stage      = 0; // 0 .. pp_size - 1
};

class DpEpTopology {
public:
    DpEpTopology() = default;

    // Validate (dp_size, tp_size, ep_size, pp_size) without mutating state.
    static bool validate(
        int dp_size,
        int tp_size,
        int ep_size,
        int pp_size = 1,
        std::string* err = nullptr);

    // Validate and initialize this topology descriptor.
    bool init(
        int dp_size,
        int tp_size,
        int ep_size,
        int pp_size = 1,
        std::string* err = nullptr);

    bool valid() const noexcept        { return valid_; }
    bool is_dp_active() const noexcept { return valid_ && dp_size_ > 1; }
    bool is_ep_active() const noexcept { return valid_ && ep_size_ > 1; }
    bool needs_a2a() const noexcept    { return valid_ && dp_size_ > 1 && ep_size_ > 1; }

    int dp_size() const noexcept     { return dp_size_; }
    int tp_size() const noexcept     { return tp_size_; }
    int ep_size() const noexcept     { return ep_size_; }
    int pp_size() const noexcept     { return pp_size_; }
    int total_ranks() const noexcept { return total_ranks_; }

    // Map global rank [0 .. total_ranks-1] -> (dp_group, tp_rank_in_dp, ep_rank, pp_stage).
    DpEpRankMapping map_rank(int global_rank) const noexcept;

    // Inverse mapping for pp_size == 1: (dp_group, tp_rank_in_dp) -> global_rank (-1 if invalid).
    int global_rank(int dp_group, int tp_rank_in_dp) const noexcept;

    // Returns all global ranks belonging to `dp_group` (ordered by tp_rank_in_dp).
    std::vector<int> ranks_in_dp_group(int dp_group) const;

    // Returns the ep_size global ranks forming `global_rank`'s MoE All-to-All peer group
    // (ordered by ep_rank = 0 .. ep_size - 1).
    std::vector<int> ep_peer_ranks(int global_rank) const;

    // Exact contiguous [start, start + count) expert partition owned by `global_rank`.
    ExpertRange expert_range_for_rank(int global_rank, int num_experts) const noexcept;

    // Exact owner (ep_rank, local_eid) of `global_eid` across this topology's EP group.
    ExpertOwner owner_of_expert(int global_eid, int num_experts) const noexcept;

    // Unique KV cache capacity multiplier relative to pure TP across the same GPU count:
    //   - dp_size == 1 (pure TP / TP+EP / PPxTP): 1x
    //   - dp_size == 4 (DP=4+EP=4 or DP=4xTP=2+EP=8): 4x
    //   - dp_size == 8 (DP=8+EP=8): 8x
    int kv_capacity_multiplier() const noexcept { return valid_ ? dp_size_ : 1; }

    // Total unique KV tokens across all dp_size independent KV pools (overflow-clamped).
    uint64_t total_unique_kv_tokens(uint64_t kv_tokens_per_dp_group) const noexcept;

    // Reduction factor in redundant MLA/DSA KV HBM traffic per unique token (== dp_size).
    double kv_traffic_reduction_factor() const noexcept {
        return static_cast<double>(kv_capacity_multiplier());
    }

private:
    bool valid_       = false;
    int  dp_size_     = 1;
    int  tp_size_     = 1;
    int  ep_size_     = 1;
    int  pp_size_     = 1;
    int  total_ranks_ = 1;
};

// ============================================================================
// 3. DpEpStepSync: Thread-Safe Multi-DP Step Barrier, Dummy-Step & Alignment
// ============================================================================

enum class DpStepRole : uint8_t {
    kIdleAll       = 0, // All DP groups have 0 work -> skip GPU step entirely
    kActiveDecode  = 1, // Active decode attention + MoE A2A
    kActivePrefill = 2, // Active chunked prefill attention (aligned cap) + MoE A2A
    kDummyMoEOnly  = 3, // Local 0 tokens: skip attention, enter MoE A2A with local_T=0
};

struct DpStepAlignConfig {
    int  prefill_chunk_under_decode = 256;  // Tight prefill cap whenever ANY peer DP group is decoding
    int  prefill_chunk_solo         = 4096; // Full prefill chunk when no peer DP group is decoding
    int  min_prefill_chunk          = 64;   // Minimum progress floor when capping prefill chunks
    int  max_tokens_per_dp          = 4096; // Hard per-DP-group token cap (<= 0 disables extra clamp)
    bool balance_prefill_chunks     = false;// Optional: balance concurrent prefillers to min_pending * skew
    int  max_prefill_skew_ratio     = 4;    // Used when balance_prefill_chunks == true
};

struct DpGroupStepProposal {
    int  dp_group             = 0;
    int  active_decode_reqs   = 0;     // Running decode requests in this DP group
    int  decode_tokens        = 0;     // Total decode/verify tokens (e.g. B * (spec_k + 1))
    int  pending_prefill_toks = 0;     // Remaining prefill tokens for next prefill request
    int  prefill_chunk_cap    = 4096;  // Group's configured prefill_chunk_size
    bool prefer_prefill       = false; // True if this group prefers a prefill step when both > 0
};

struct DpGroupStepPlan {
    DpStepRole role                 = DpStepRole::kIdleAll;
    int        scheduled_tokens     = 0;     // Exact local_T for this DP group (0 for Dummy/IdleAll)
    int        aligned_chunk_cap    = 0;     // Effective prefill cap decided for this step
    int        global_active_groups = 0;     // Count of DP groups with scheduled_tokens > 0
    int        global_total_tokens  = 0;     // Sum of scheduled_tokens across all dp_size groups
    int        global_max_tokens    = 0;     // Max scheduled_tokens across all dp_size groups
    uint64_t   step_id              = 0;     // Monotonic active cluster step ID
    bool       participate_in_moe   = false; // True iff global_active_groups > 0 (incl. kDummyMoEOnly!)
    bool       prefill_throttled    = false; // True if this group's prefill chunk was tightened for peer decode
};

struct DpEpStepSyncStats {
    uint64_t active_steps            = 0;
    uint64_t idle_ticks              = 0;
    uint64_t dummy_group_steps       = 0;
    uint64_t prefill_throttled_steps = 0;
};

// Pure stateless alignment planner (zero locking, deterministic, unit-testable).
// Computes coordinated per-DP-group step plans from `proposals[0..dp_size-1]`.
void compute_dp_aligned_step(
    const DpGroupStepProposal* proposals,
    int dp_size,
    const DpStepAlignConfig& cfg,
    DpGroupStepPlan* out_plans,
    uint64_t next_step_id) noexcept;

class DpEpStepSync {
public:
    explicit DpEpStepSync(int dp_size = 1, const DpStepAlignConfig& cfg = {});
    ~DpEpStepSync();

    DpEpStepSync(const DpEpStepSync&) = delete;
    DpEpStepSync& operator=(const DpEpStepSync&) = delete;

    // Reconfigure for a new dp_size / alignment config (must be called while idle).
    void reset(int dp_size, const DpStepAlignConfig& cfg = {});

    int dp_size() const noexcept { return dp_size_; }
    const DpStepAlignConfig& config() const noexcept { return cfg_; }

    // Fast-path when dp_size == 1 (zero mutex/CV overhead!).
    // When dp_size > 1: blocks until all dp_size DP groups arrive, computes aligned
    // plans (including kDummyMoEOnly for idle groups & prefill throttling under decode),
    // and wakes all groups simultaneously. Returns false if shutdown() was triggered.
    bool arrive_and_align(
        int dp_group,
        const DpGroupStepProposal& proposal,
        DpGroupStepPlan& out_plan);

    // Same as arrive_and_align(), with a bounded timeout to detect stalled workers.
    // Returns false on timeout or shutdown().
    bool arrive_and_align_for(
        int dp_group,
        const DpGroupStepProposal& proposal,
        DpGroupStepPlan& out_plan,
        std::chrono::milliseconds timeout);

    // Reusable post-step barrier across all dp_size DP groups (no-op when dp_size == 1).
    bool barrier_step_done(int dp_group);

    // Unblock all waiting threads cleanly during engine shutdown or sleep.
    void shutdown();

    bool is_shutdown() const noexcept {
        return shutdown_.load(std::memory_order_acquire);
    }

    DpEpStepSyncStats get_stats() const;

private:
    bool arrive_and_align_impl(
        int dp_group,
        const DpGroupStepProposal& proposal,
        DpGroupStepPlan& out_plan,
        bool timed,
        std::chrono::milliseconds timeout);

    int               dp_size_ = 1;
    DpStepAlignConfig cfg_{};

    mutable std::mutex      mu_;
    std::condition_variable cv_;
    std::atomic<bool>       shutdown_{false};

    // Double-buffered generation state prevents any ABA / premature overwrite race.
    uint64_t gen_          = 0;
    int      arrived_      = 0;
    uint64_t step_id_      = 0;
    std::array<std::array<DpGroupStepProposal, kMaxTp>, 2> proposals_{};
    std::array<std::array<DpGroupStepPlan, kMaxTp>, 2>     plans_{};
    std::array<std::array<uint8_t, kMaxTp>, 2>             seen_{};

    // Separate post-step completion barrier state.
    uint64_t done_gen_     = 0;
    int      done_arrived_ = 0;

    DpEpStepSyncStats stats_{};
};

// ============================================================================
// 4. DpPrefixRouter: FNV-1a + Rendezvous Prefix-Aware Router with Load Cap
// ============================================================================

struct DpPrefixRouterConfig {
    int      dp_size               = 1;
    int      prefix_hash_tokens    = 256;  // First N prompt tokens hashed for session affinity
    int      min_prefix_tokens     = 16;   // Below this length, route purely by least load
    int      max_load_imbalance    = 2;    // Allow sticky group iff active <= min_active + cap
    double   max_kv_util_threshold = 0.90; // Spill when sticky group's KV utilization >= threshold
    uint64_t hash_seed             = 0xCBF29CE484222325ULL; // 64-bit FNV-1a offset basis
};

struct DpGroupLoad {
    int    active_reqs    = 0;
    int    queued_tokens  = 0;
    double kv_utilization = 0.0; // [0.0 .. 1.0]
    bool   healthy        = true;
};

struct DpRouteDecision {
    int      dp_group             = 0;
    int      preferred_group      = 0;
    uint64_t prefix_hash          = 0ULL;
    bool     used_prefix_affinity = false;
    bool     spilled_for_load     = false;
};

struct DpPrefixRouterStats {
    uint64_t total_routed  = 0;
    uint64_t prefix_hits   = 0;
    uint64_t load_spills   = 0;
    std::array<uint64_t, kMaxTp> per_group_routed{};
};

class DpPrefixRouter {
public:
    explicit DpPrefixRouter(const DpPrefixRouterConfig& cfg = {});

    void init(const DpPrefixRouterConfig& cfg);
    void reset_loads();

    int dp_size() const noexcept { return cfg_.dp_size; }
    const DpPrefixRouterConfig& config() const noexcept { return cfg_; }

    // Deterministic FNV-1a 64-bit hash (with SplitMix64 avalanche) of first `N` prompt tokens.
    static uint64_t hash_prompt_prefix(
        const int32_t* tokens,
        int num_tokens,
        int max_prefix_tokens,
        uint64_t seed = 0xCBF29CE484222325ULL) noexcept;

    // Deterministic FNV-1a 64-bit hash of an arbitrary session/prefix byte string.
    static uint64_t hash_bytes(
        std::string_view key,
        uint64_t seed = 0xCBF29CE484222325ULL) noexcept;

    // Rendezvous (HRW) score of `dp_group` for `prefix_hash`.
    static uint64_t rendezvous_score(uint64_t prefix_hash, int dp_group) noexcept;

    // Stateless routing against caller-supplied load snapshot (zero lock contention).
    DpRouteDecision route_prompt_with_loads(
        const int32_t* tokens,
        int num_tokens,
        const DpGroupLoad* loads,
        int num_loads) const noexcept;

    // Thread-safe stateful routing using internally tracked per-DP-group loads.
    // When `record_assignment == true`, atomically increments assigned group's active_reqs & queued_tokens.
    DpRouteDecision route_prompt(
        const int32_t* tokens,
        int num_tokens,
        bool record_assignment = false);

    DpRouteDecision route_session_key(
        std::string_view session_key,
        int prompt_tokens = 0,
        bool record_assignment = false);

    void set_group_load(int dp_group, const DpGroupLoad& load);
    void set_group_kv_utilization(int dp_group, double kv_utilization);
    void set_group_healthy(int dp_group, bool healthy);
    void on_request_assigned(int dp_group, int prompt_tokens);
    void on_request_completed(int dp_group, int prompt_tokens);

    DpGroupLoad         get_group_load(int dp_group) const;
    DpPrefixRouterStats get_stats() const;

private:
    DpRouteDecision route_and_record_impl(
        uint64_t prefix_hash,
        bool allow_affinity,
        int prompt_tokens,
        bool record_assignment);

    DpRouteDecision select_from_hash(
        uint64_t prefix_hash,
        bool allow_affinity,
        const DpGroupLoad* loads,
        int num_loads) const noexcept;

    DpPrefixRouterConfig cfg_{};

    mutable std::mutex             mu_;
    std::array<DpGroupLoad, kMaxTp> loads_{};
    DpPrefixRouterStats            stats_{};
};

} // namespace sybila
