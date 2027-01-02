#include "sybila/dp_ep.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace sybila {

namespace {

inline DpStepAlignConfig sanitize_align_cfg(const DpStepAlignConfig& in) noexcept {
    DpStepAlignConfig c = in;
    if (c.min_prefill_chunk < 1) c.min_prefill_chunk = 1;
    if (c.prefill_chunk_under_decode < c.min_prefill_chunk) {
        c.prefill_chunk_under_decode = c.min_prefill_chunk;
    }
    if (c.prefill_chunk_solo < c.min_prefill_chunk) {
        c.prefill_chunk_solo = c.min_prefill_chunk;
    }
    if (c.max_prefill_skew_ratio < 1) c.max_prefill_skew_ratio = 1;
    return c;
}

inline double sanitize_kv_util(double u) noexcept {
    if (!std::isfinite(u) || u < 0.0) return 0.0;
    if (u > 1.0) return 1.0;
    return u;
}

} // namespace

// ============================================================================
// 1. DpEpTopology Implementation
// ============================================================================

bool DpEpTopology::validate(
    int dp_size,
    int tp_size,
    int ep_size,
    int pp_size,
    std::string* err)
{
    return validate_parallel_topology(dp_size, tp_size, ep_size, pp_size, err, false);
}

bool DpEpTopology::init(
    int dp_size,
    int tp_size,
    int ep_size,
    int pp_size,
    std::string* err)
{
    if (!validate(dp_size, tp_size, ep_size, pp_size, err)) {
        valid_ = false;
        return false;
    }
    valid_       = true;
    dp_size_     = dp_size;
    tp_size_     = tp_size;
    ep_size_     = ep_size;
    pp_size_     = pp_size;
    total_ranks_ = (dp_size_ > 1) ? (dp_size_ * tp_size_) : (pp_size_ * tp_size_);
    return true;
}

DpEpRankMapping DpEpTopology::map_rank(int global_rank) const noexcept {
    DpEpRankMapping m{};
    if (!valid_ || global_rank < 0 || global_rank >= total_ranks_) {
        m.global_rank   = -1;
        m.dp_group      = -1;
        m.tp_rank_in_dp = -1;
        m.ep_rank       = -1;
        m.pp_stage      = -1;
        return m;
    }

    m.global_rank = global_rank;
    if (dp_size_ > 1) {
        m.pp_stage      = 0;
        m.dp_group      = global_rank / tp_size_;
        m.tp_rank_in_dp = global_rank % tp_size_;
        if (ep_size_ == total_ranks_) {
            m.ep_rank = global_rank;
        } else {
            // ep_size_ == dp_size_
            m.ep_rank = m.dp_group;
        }
    } else {
        m.dp_group      = 0;
        m.pp_stage      = global_rank / tp_size_;
        m.tp_rank_in_dp = global_rank % tp_size_;
        m.ep_rank       = (ep_size_ == tp_size_ && ep_size_ > 1) ? m.tp_rank_in_dp : 0;
    }
    return m;
}

int DpEpTopology::global_rank(int dp_group, int tp_rank_in_dp) const noexcept {
    if (!valid_ || pp_size_ != 1) return -1;
    if (dp_group < 0 || dp_group >= dp_size_) return -1;
    if (tp_rank_in_dp < 0 || tp_rank_in_dp >= tp_size_) return -1;
    return dp_group * tp_size_ + tp_rank_in_dp;
}

std::vector<int> DpEpTopology::ranks_in_dp_group(int dp_group) const {
    std::vector<int> out;
    if (!valid_ || dp_group < 0 || dp_group >= dp_size_) return out;
    if (dp_size_ > 1) {
        out.reserve(static_cast<size_t>(tp_size_));
        const int base = dp_group * tp_size_;
        for (int tr = 0; tr < tp_size_; ++tr) {
            out.push_back(base + tr);
        }
    } else {
        out.reserve(static_cast<size_t>(total_ranks_));
        for (int r = 0; r < total_ranks_; ++r) {
            out.push_back(r);
        }
    }
    return out;
}

std::vector<int> DpEpTopology::ep_peer_ranks(int rank) const {
    std::vector<int> out;
    if (!valid_ || rank < 0 || rank >= total_ranks_) return out;
    const DpEpRankMapping me = map_rank(rank);

    if (dp_size_ > 1) {
        out.reserve(static_cast<size_t>(ep_size_));
        if (ep_size_ == total_ranks_) {
            for (int r = 0; r < total_ranks_; ++r) {
                out.push_back(r);
            }
        } else {
            // ep_size_ == dp_size_: peer group shares tp_rank_in_dp across all dp_groups
            for (int g = 0; g < dp_size_; ++g) {
                out.push_back(g * tp_size_ + me.tp_rank_in_dp);
            }
        }
    } else if (ep_size_ > 1) {
        // Zero-A2A TP+EP inside the rank's pipeline stage
        out.reserve(static_cast<size_t>(tp_size_));
        const int stage_base = me.pp_stage * tp_size_;
        for (int tr = 0; tr < tp_size_; ++tr) {
            out.push_back(stage_base + tr);
        }
    } else {
        out.push_back(rank);
    }
    return out;
}

ExpertRange DpEpTopology::expert_range_for_rank(int rank, int num_experts) const noexcept {
    if (!valid_ || rank < 0 || rank >= total_ranks_ || num_experts <= 0) {
        return {0, 0};
    }
    const DpEpRankMapping m = map_rank(rank);
    return ep_expert_range(num_experts, ep_size_, m.ep_rank);
}

ExpertOwner DpEpTopology::owner_of_expert(int global_eid, int num_experts) const noexcept {
    if (!valid_) return {-1, -1};
    return ep_expert_owner(global_eid, num_experts, ep_size_);
}

uint64_t DpEpTopology::total_unique_kv_tokens(uint64_t kv_tokens_per_dp_group) const noexcept {
    const uint64_t mult = static_cast<uint64_t>(kv_capacity_multiplier());
    if (mult == 0 || kv_tokens_per_dp_group == 0) return 0ULL;
    if (kv_tokens_per_dp_group > (std::numeric_limits<uint64_t>::max() / mult)) {
        return std::numeric_limits<uint64_t>::max();
    }
    return kv_tokens_per_dp_group * mult;
}

// ============================================================================
// 3. DpEpStepSync & Stateless compute_dp_aligned_step
// ============================================================================

void compute_dp_aligned_step(
    const DpGroupStepProposal* proposals,
    int dp_size,
    const DpStepAlignConfig& cfg_in,
    DpGroupStepPlan* out_plans,
    uint64_t next_step_id) noexcept
{
    if (proposals == nullptr || out_plans == nullptr || dp_size <= 0) return;

    const DpStepAlignConfig cfg = sanitize_align_cfg(cfg_in);
    const int n = std::min(dp_size, kMaxTp);

    // Classify each DP group's intent (decode vs prefill vs idle)
    bool any_decode  = false;
    bool any_prefill = false;
    int  min_pending_prefill = std::numeric_limits<int>::max();

    std::array<bool, kMaxTp> wants_prefill{};
    std::array<bool, kMaxTp> wants_decode{};

    for (int g = 0; g < n; ++g) {
        const auto& p = proposals[g];
        const int dec_t = (p.decode_tokens > 0) ? p.decode_tokens : 0;
        const int pf_t  = (p.pending_prefill_toks > 0) ? p.pending_prefill_toks : 0;

        if (dec_t > 0 && (pf_t == 0 || !p.prefer_prefill)) {
            wants_decode[static_cast<size_t>(g)] = true;
            any_decode = true;
        } else if (pf_t > 0) {
            wants_prefill[static_cast<size_t>(g)] = true;
            any_prefill = true;
            if (pf_t < min_pending_prefill) min_pending_prefill = pf_t;
        }
    }

    int global_active = 0;
    int global_total  = 0;
    int global_max    = 0;

    for (int g = 0; g < n; ++g) {
        auto& pl = out_plans[g];
        pl = DpGroupStepPlan{};
        const auto& p = proposals[g];

        if (wants_decode[static_cast<size_t>(g)]) {
            int toks = p.decode_tokens;
            if (cfg.max_tokens_per_dp > 0 && toks > cfg.max_tokens_per_dp) {
                toks = cfg.max_tokens_per_dp;
            }
            pl.role             = DpStepRole::kActiveDecode;
            pl.scheduled_tokens = toks;
            pl.aligned_chunk_cap = 0;
            pl.prefill_throttled = false;
        } else if (wants_prefill[static_cast<size_t>(g)]) {
            int nominal_cap = (p.prefill_chunk_cap > 0) ? p.prefill_chunk_cap : cfg.prefill_chunk_solo;
            if (cfg.max_tokens_per_dp > 0 && nominal_cap > cfg.max_tokens_per_dp) {
                nominal_cap = cfg.max_tokens_per_dp;
            }
            int eff_cap = nominal_cap;
            bool throttled = false;

            if (any_decode) {
                // Prevent decoding DP groups from stalling behind 1 giant prefill chunk!
                const int decode_cap = std::max(cfg.min_prefill_chunk, cfg.prefill_chunk_under_decode);
                if (eff_cap > decode_cap) {
                    eff_cap = decode_cap;
                    throttled = (p.pending_prefill_toks > eff_cap);
                }
            } else if (cfg.balance_prefill_chunks && any_prefill &&
                       min_pending_prefill < std::numeric_limits<int>::max()) {
                const int64_t skew_lim64 =
                    static_cast<int64_t>(min_pending_prefill) * static_cast<int64_t>(cfg.max_prefill_skew_ratio);
                const int skew_cap = static_cast<int>(
                    std::min<int64_t>(static_cast<int64_t>(nominal_cap),
                                      std::max<int64_t>(static_cast<int64_t>(cfg.min_prefill_chunk), skew_lim64)));
                if (eff_cap > skew_cap) {
                    eff_cap = skew_cap;
                    throttled = (p.pending_prefill_toks > eff_cap);
                }
            }

            if (eff_cap < 1) eff_cap = 1;
            const int toks = std::min(p.pending_prefill_toks, eff_cap);
            pl.role              = DpStepRole::kActivePrefill;
            pl.scheduled_tokens  = toks;
            pl.aligned_chunk_cap = eff_cap;
            pl.prefill_throttled = throttled;
        } else {
            pl.role              = DpStepRole::kIdleAll;
            pl.scheduled_tokens  = 0;
            pl.aligned_chunk_cap = 0;
            pl.prefill_throttled = false;
        }

        if (pl.scheduled_tokens > 0) {
            ++global_active;
            global_total += pl.scheduled_tokens;
            if (pl.scheduled_tokens > global_max) global_max = pl.scheduled_tokens;
        }
    }

    const bool any_active = (global_active > 0);
    for (int g = 0; g < n; ++g) {
        auto& pl = out_plans[g];
        pl.global_active_groups = global_active;
        pl.global_total_tokens  = global_total;
        pl.global_max_tokens    = global_max;
        pl.participate_in_moe   = any_active;
        pl.step_id              = any_active ? next_step_id : 0ULL;

        if (any_active && pl.scheduled_tokens == 0) {
            // Idle DP group skips Attention compute but participates in MoE UVA P2P A2A!
            pl.role = DpStepRole::kDummyMoEOnly;
        }
    }
}

DpEpStepSync::DpEpStepSync(int dp_size, const DpStepAlignConfig& cfg) {
    reset(dp_size, cfg);
}

DpEpStepSync::~DpEpStepSync() {
    shutdown();
}

void DpEpStepSync::reset(int dp_size, const DpStepAlignConfig& cfg) {
    std::lock_guard<std::mutex> lk(mu_);
    dp_size_      = std::clamp(dp_size, 1, kMaxTp);
    cfg_          = sanitize_align_cfg(cfg);
    shutdown_.store(false, std::memory_order_release);
    gen_          = 0;
    arrived_      = 0;
    step_id_      = 0;
    done_gen_     = 0;
    done_arrived_ = 0;
    stats_        = DpEpStepSyncStats{};
    for (int b = 0; b < 2; ++b) {
        seen_[static_cast<size_t>(b)].fill(0u);
    }
}

void DpEpStepSync::shutdown() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        shutdown_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
}

bool DpEpStepSync::arrive_and_align_impl(
    int dp_group,
    const DpGroupStepProposal& proposal,
    DpGroupStepPlan& out_plan,
    bool timed,
    std::chrono::milliseconds timeout)
{
    if (dp_size_ <= 1) {
        // Zero-overhead dp_size == 1 fast path (no mutex, no CV!)
        if (shutdown_.load(std::memory_order_acquire)) return false;
        compute_dp_aligned_step(&proposal, 1, cfg_, &out_plan, 1ULL);
        return true;
    }

    if (dp_group < 0 || dp_group >= dp_size_) return false;

    std::unique_lock<std::mutex> lk(mu_);
    if (shutdown_.load(std::memory_order_acquire)) return false;

    const uint64_t my_gen = gen_;
    const size_t   buf    = static_cast<size_t>(my_gen & 1ULL);
    const size_t   gidx   = static_cast<size_t>(dp_group);

    // Guard against accidental double arrival by the same dp_group in the same generation
    if (seen_[buf][gidx] != 0u) return false;
    seen_[buf][gidx]      = 1u;
    proposals_[buf][gidx] = proposal;
    proposals_[buf][gidx].dp_group = dp_group;

    if (++arrived_ == dp_size_) {
        compute_dp_aligned_step(
            proposals_[buf].data(),
            dp_size_,
            cfg_,
            plans_[buf].data(),
            step_id_ + 1ULL);

        if (plans_[buf][0].global_active_groups > 0) {
            ++step_id_;
            ++stats_.active_steps;
            for (int g = 0; g < dp_size_; ++g) {
                const auto& pl = plans_[buf][static_cast<size_t>(g)];
                if (pl.role == DpStepRole::kDummyMoEOnly) ++stats_.dummy_group_steps;
                if (pl.prefill_throttled) ++stats_.prefill_throttled_steps;
            }
        } else {
            ++stats_.idle_ticks;
        }

        arrived_ = 0;
        const size_t next_buf = static_cast<size_t>((my_gen + 1ULL) & 1ULL);
        seen_[next_buf].fill(0u);
        ++gen_;
        out_plan = plans_[buf][gidx];
        lk.unlock();
        cv_.notify_all();
        return true;
    }

    auto pred = [&]() {
        return gen_ != my_gen || shutdown_.load(std::memory_order_acquire);
    };
    if (timed) {
        const bool ready = cv_.wait_for(lk, timeout, pred);
        if (!ready || gen_ == my_gen) {
            // Cleanly roll back this thread's arrival if the generation did not complete
            if (gen_ == my_gen && seen_[buf][gidx] != 0u) {
                seen_[buf][gidx] = 0u;
                if (arrived_ > 0) --arrived_;
            }
            return false;
        }
    } else {
        cv_.wait(lk, pred);
        if (gen_ == my_gen) return false; // woke due to shutdown before generation completed
    }
    out_plan = plans_[buf][gidx];
    return true;
}

bool DpEpStepSync::arrive_and_align(
    int dp_group,
    const DpGroupStepProposal& proposal,
    DpGroupStepPlan& out_plan)
{
    return arrive_and_align_impl(dp_group, proposal, out_plan, false, std::chrono::milliseconds(0));
}

bool DpEpStepSync::arrive_and_align_for(
    int dp_group,
    const DpGroupStepProposal& proposal,
    DpGroupStepPlan& out_plan,
    std::chrono::milliseconds timeout)
{
    return arrive_and_align_impl(dp_group, proposal, out_plan, true, timeout);
}

bool DpEpStepSync::barrier_step_done(int dp_group) {
    if (dp_size_ <= 1) {
        return !shutdown_.load(std::memory_order_acquire);
    }
    if (dp_group < 0 || dp_group >= dp_size_) return false;

    std::unique_lock<std::mutex> lk(mu_);
    if (shutdown_.load(std::memory_order_acquire)) return false;

    const uint64_t my_gen = done_gen_;
    if (++done_arrived_ == dp_size_) {
        done_arrived_ = 0;
        ++done_gen_;
        lk.unlock();
        cv_.notify_all();
        return true;
    }

    cv_.wait(lk, [&]() {
        return done_gen_ != my_gen || shutdown_.load(std::memory_order_acquire);
    });
    return done_gen_ != my_gen;
}

DpEpStepSyncStats DpEpStepSync::get_stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

// ============================================================================
// 4. DpPrefixRouter Implementation (FNV-1a + Rendezvous + Imbalance Cap)
// ============================================================================

DpPrefixRouter::DpPrefixRouter(const DpPrefixRouterConfig& cfg) {
    init(cfg);
}

void DpPrefixRouter::init(const DpPrefixRouterConfig& cfg) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = cfg;
    cfg_.dp_size            = std::clamp(cfg_.dp_size, 1, kMaxTp);
    cfg_.prefix_hash_tokens = std::max(1, cfg_.prefix_hash_tokens);
    cfg_.min_prefix_tokens  = std::max(0, cfg_.min_prefix_tokens);
    cfg_.max_load_imbalance = std::max(0, cfg_.max_load_imbalance);
    if (!std::isfinite(cfg_.max_kv_util_threshold) || cfg_.max_kv_util_threshold <= 0.0) {
        cfg_.max_kv_util_threshold = 0.90;
    } else if (cfg_.max_kv_util_threshold > 1.0) {
        cfg_.max_kv_util_threshold = 1.0;
    }
    loads_.fill(DpGroupLoad{});
    stats_ = DpPrefixRouterStats{};
}

void DpPrefixRouter::reset_loads() {
    std::lock_guard<std::mutex> lk(mu_);
    loads_.fill(DpGroupLoad{});
    stats_ = DpPrefixRouterStats{};
}

uint64_t DpPrefixRouter::hash_prompt_prefix(
    const int32_t* tokens,
    int num_tokens,
    int max_prefix_tokens,
    uint64_t seed) noexcept
{
    constexpr uint64_t kFnvPrime = 0x00000100000001B3ULL;
    uint64_t h = seed;
    if (tokens == nullptr || num_tokens <= 0 || max_prefix_tokens <= 0) {
        return splitmix64(h);
    }
    const int n = std::min(num_tokens, max_prefix_tokens);
    for (int i = 0; i < n; ++i) {
        const uint32_t u = static_cast<uint32_t>(tokens[i]);
        h ^= static_cast<uint64_t>(u & 0xFFu);         h *= kFnvPrime;
        h ^= static_cast<uint64_t>((u >> 8) & 0xFFu);  h *= kFnvPrime;
        h ^= static_cast<uint64_t>((u >> 16) & 0xFFu); h *= kFnvPrime;
        h ^= static_cast<uint64_t>((u >> 24) & 0xFFu); h *= kFnvPrime;
    }
    return splitmix64(h);
}

uint64_t DpPrefixRouter::hash_bytes(std::string_view key, uint64_t seed) noexcept {
    constexpr uint64_t kFnvPrime = 0x00000100000001B3ULL;
    uint64_t h = seed;
    for (unsigned char c : key) {
        h ^= static_cast<uint64_t>(c);
        h *= kFnvPrime;
    }
    return splitmix64(h);
}

uint64_t DpPrefixRouter::rendezvous_score(uint64_t prefix_hash, int dp_group) noexcept {
    const uint64_t salt = static_cast<uint64_t>(dp_group + 1) * 0x9E3779B97F4A7C15ULL;
    return splitmix64(prefix_hash ^ salt);
}

DpRouteDecision DpPrefixRouter::select_from_hash(
    uint64_t prefix_hash,
    bool allow_affinity,
    const DpGroupLoad* loads,
    int num_loads) const noexcept
{
    DpRouteDecision dec{};
    dec.prefix_hash = prefix_hash;

    const int dp = std::clamp((num_loads > 0) ? std::min(cfg_.dp_size, num_loads) : cfg_.dp_size, 1, kMaxTp);
    if (dp <= 1) {
        dec.dp_group             = 0;
        dec.preferred_group      = 0;
        dec.used_prefix_affinity = allow_affinity;
        dec.spilled_for_load     = false;
        return dec;
    }

    auto get_load = [&](int g) noexcept -> DpGroupLoad {
        if (loads != nullptr && g >= 0 && g < num_loads) {
            DpGroupLoad l = loads[g];
            if (l.active_reqs < 0) l.active_reqs = 0;
            if (l.queued_tokens < 0) l.queued_tokens = 0;
            l.kv_utilization = sanitize_kv_util(l.kv_utilization);
            return l;
        }
        return DpGroupLoad{};
    };

    // 1. Find Rendezvous-hash preferred healthy group & global minimum active load
    int      preferred      = -1;
    uint64_t best_hrw_score = 0ULL;
    int      min_active     = std::numeric_limits<int>::max();
    int      healthy_count  = 0;

    std::array<uint64_t, kMaxTp> hrw{};
    std::array<DpGroupLoad, kMaxTp> snap{};

    for (int g = 0; g < dp; ++g) {
        snap[static_cast<size_t>(g)] = get_load(g);
        hrw[static_cast<size_t>(g)]  = rendezvous_score(prefix_hash, g);
        if (!snap[static_cast<size_t>(g)].healthy) continue;
        ++healthy_count;
        if (snap[static_cast<size_t>(g)].active_reqs < min_active) {
            min_active = snap[static_cast<size_t>(g)].active_reqs;
        }
        if (preferred < 0 || hrw[static_cast<size_t>(g)] > best_hrw_score) {
            preferred      = g;
            best_hrw_score = hrw[static_cast<size_t>(g)];
        }
    }

    // Fallback if all groups marked unhealthy: treat all as eligible
    const bool ignore_health = (healthy_count == 0);
    if (ignore_health) {
        preferred      = 0;
        best_hrw_score = hrw[0];
        min_active     = snap[0].active_reqs;
        for (int g = 1; g < dp; ++g) {
            if (snap[static_cast<size_t>(g)].active_reqs < min_active) {
                min_active = snap[static_cast<size_t>(g)].active_reqs;
            }
            if (hrw[static_cast<size_t>(g)] > best_hrw_score) {
                preferred      = g;
                best_hrw_score = hrw[static_cast<size_t>(g)];
            }
        }
    }

    dec.preferred_group = preferred;

    // 2. Check if Rendezvous-preferred warm DP group satisfies both imbalance & KV caps
    const auto& pref_load = snap[static_cast<size_t>(preferred)];
    const bool pref_within_load =
        (pref_load.active_reqs <= min_active + cfg_.max_load_imbalance);
    const bool pref_within_kv =
        (pref_load.kv_utilization < cfg_.max_kv_util_threshold);

    if (allow_affinity && pref_within_load && pref_within_kv) {
        dec.dp_group             = preferred;
        dec.used_prefix_affinity = true;
        dec.spilled_for_load     = false;
        return dec;
    }

    // 3. Spillover / Least-Loaded Selection (prefers under-KV-threshold, lowest active_reqs,
    //    lowest queued_tokens, lowest kv_utilization, breaking ties by highest Rendezvous score
    //    so overflow from a hot prefix lands consistently on the same warm secondary DP group!)
    auto is_better = [&](int cand, int cur, bool require_kv_ok) noexcept -> bool {
        if (cur < 0) return true;
        const auto& lc = snap[static_cast<size_t>(cand)];
        const auto& lb = snap[static_cast<size_t>(cur)];
        if (!require_kv_ok) {
            if (std::fabs(lc.kv_utilization - lb.kv_utilization) > 1e-6) {
                return lc.kv_utilization < lb.kv_utilization;
            }
        }
        if (lc.active_reqs != lb.active_reqs) return lc.active_reqs < lb.active_reqs;
        if (lc.queued_tokens != lb.queued_tokens) return lc.queued_tokens < lb.queued_tokens;
        if (std::fabs(lc.kv_utilization - lb.kv_utilization) > 1e-6) {
            return lc.kv_utilization < lb.kv_utilization;
        }
        return hrw[static_cast<size_t>(cand)] > hrw[static_cast<size_t>(cur)];
    };

    int chosen = -1;
    // Pass A: healthy & below KV threshold
    for (int g = 0; g < dp; ++g) {
        const auto& lg = snap[static_cast<size_t>(g)];
        if (!ignore_health && !lg.healthy) continue;
        if (lg.kv_utilization >= cfg_.max_kv_util_threshold) continue;
        if (is_better(g, chosen, true)) chosen = g;
    }
    // Pass B: all healthy groups above KV threshold -> choose lowest KV utilization
    if (chosen < 0) {
        for (int g = 0; g < dp; ++g) {
            const auto& lg = snap[static_cast<size_t>(g)];
            if (!ignore_health && !lg.healthy) continue;
            if (is_better(g, chosen, false)) chosen = g;
        }
    }
    if (chosen < 0) chosen = preferred;

    dec.dp_group             = chosen;
    dec.used_prefix_affinity = (allow_affinity && chosen == preferred);
    dec.spilled_for_load     = (allow_affinity && chosen != preferred);
    return dec;
}

DpRouteDecision DpPrefixRouter::route_prompt_with_loads(
    const int32_t* tokens,
    int num_tokens,
    const DpGroupLoad* loads,
    int num_loads) const noexcept
{
    const uint64_t h = hash_prompt_prefix(tokens, num_tokens, cfg_.prefix_hash_tokens, cfg_.hash_seed);
    const bool allow_affinity = (tokens != nullptr && num_tokens >= cfg_.min_prefix_tokens);
    return select_from_hash(h, allow_affinity, loads, num_loads);
}

DpRouteDecision DpPrefixRouter::route_and_record_impl(
    uint64_t prefix_hash,
    bool allow_affinity,
    int prompt_tokens,
    bool record_assignment)
{
    if (cfg_.dp_size <= 1) {
        // Zero-overhead dp_size == 1 fast path
        DpRouteDecision dec{};
        dec.dp_group             = 0;
        dec.preferred_group      = 0;
        dec.prefix_hash          = prefix_hash;
        dec.used_prefix_affinity = allow_affinity;
        dec.spilled_for_load     = false;
        if (record_assignment) {
            std::lock_guard<std::mutex> lk(mu_);
            loads_[0].active_reqs   += 1;
            loads_[0].queued_tokens += std::max(0, prompt_tokens);
            ++stats_.total_routed;
            ++stats_.per_group_routed[0];
            if (dec.used_prefix_affinity) ++stats_.prefix_hits;
        }
        return dec;
    }

    std::lock_guard<std::mutex> lk(mu_);
    const DpRouteDecision dec = select_from_hash(prefix_hash, allow_affinity, loads_.data(), cfg_.dp_size);
    ++stats_.total_routed;
    if (dec.dp_group >= 0 && dec.dp_group < kMaxTp) {
        ++stats_.per_group_routed[static_cast<size_t>(dec.dp_group)];
    }
    if (dec.used_prefix_affinity) ++stats_.prefix_hits;
    if (dec.spilled_for_load)     ++stats_.load_spills;

    if (record_assignment && dec.dp_group >= 0 && dec.dp_group < cfg_.dp_size) {
        auto& l = loads_[static_cast<size_t>(dec.dp_group)];
        l.active_reqs   += 1;
        l.queued_tokens += std::max(0, prompt_tokens);
    }
    return dec;
}

DpRouteDecision DpPrefixRouter::route_prompt(
    const int32_t* tokens,
    int num_tokens,
    bool record_assignment)
{
    const uint64_t h = (cfg_.dp_size <= 1)
        ? 0ULL
        : hash_prompt_prefix(tokens, num_tokens, cfg_.prefix_hash_tokens, cfg_.hash_seed);
    const bool allow_affinity = (tokens != nullptr && num_tokens >= cfg_.min_prefix_tokens);
    return route_and_record_impl(h, allow_affinity, num_tokens, record_assignment);
}

DpRouteDecision DpPrefixRouter::route_session_key(
    std::string_view session_key,
    int prompt_tokens,
    bool record_assignment)
{
    const uint64_t h = hash_bytes(session_key, cfg_.hash_seed);
    return route_and_record_impl(h, !session_key.empty(), prompt_tokens, record_assignment);
}

void DpPrefixRouter::set_group_load(int dp_group, const DpGroupLoad& load) {
    if (dp_group < 0 || dp_group >= kMaxTp) return;
    std::lock_guard<std::mutex> lk(mu_);
    DpGroupLoad clean = load;
    if (clean.active_reqs < 0) clean.active_reqs = 0;
    if (clean.queued_tokens < 0) clean.queued_tokens = 0;
    clean.kv_utilization = sanitize_kv_util(clean.kv_utilization);
    loads_[static_cast<size_t>(dp_group)] = clean;
}

void DpPrefixRouter::set_group_kv_utilization(int dp_group, double kv_utilization) {
    if (dp_group < 0 || dp_group >= kMaxTp) return;
    std::lock_guard<std::mutex> lk(mu_);
    loads_[static_cast<size_t>(dp_group)].kv_utilization = sanitize_kv_util(kv_utilization);
}

void DpPrefixRouter::set_group_healthy(int dp_group, bool healthy) {
    if (dp_group < 0 || dp_group >= kMaxTp) return;
    std::lock_guard<std::mutex> lk(mu_);
    loads_[static_cast<size_t>(dp_group)].healthy = healthy;
}

void DpPrefixRouter::on_request_assigned(int dp_group, int prompt_tokens) {
    if (dp_group < 0 || dp_group >= kMaxTp) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto& l = loads_[static_cast<size_t>(dp_group)];
    l.active_reqs   += 1;
    l.queued_tokens += std::max(0, prompt_tokens);
}

void DpPrefixRouter::on_request_completed(int dp_group, int prompt_tokens) {
    if (dp_group < 0 || dp_group >= kMaxTp) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto& l = loads_[static_cast<size_t>(dp_group)];
    l.active_reqs   = std::max(0, l.active_reqs - 1);
    l.queued_tokens = std::max(0, l.queued_tokens - std::max(0, prompt_tokens));
}

DpGroupLoad DpPrefixRouter::get_group_load(int dp_group) const {
    if (dp_group < 0 || dp_group >= kMaxTp) return DpGroupLoad{};
    std::lock_guard<std::mutex> lk(mu_);
    return loads_[static_cast<size_t>(dp_group)];
}

DpPrefixRouterStats DpPrefixRouter::get_stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

} // namespace sybila
