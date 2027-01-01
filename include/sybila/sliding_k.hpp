#pragma once

#include "sybila/types.hpp"

#include <array>
#include <cstdint>
#include <mutex>
#include <vector>

namespace sybila {

// ============================================================================
// Adaptive Sliding-K v21 Speculative Decoding Controller (Pure C++20, 0% HIP)
//
// Hardware- & model-agnostic Wave 21 adaptive controller:
//   1. Per-slot Dual-Timescale Discounted Hierarchical Hazard estimator
//      (lambda_slow, lambda_fast, lambda_stale, weak temp-bucket prior) ->
//      zero cross-request prose<->code poisoning and exact per-request survival.
//   2. Exact Right-Censored Geometric SPRT / Page-Hinkley CUSUM change-point
//      detector -> snaps prose<->code mid-generation in 2-3 steps with low
//      false-alarm rate on stationary workloads.
//   3. Hardware- & model-agnostic Dimensionless Analytical Cost Prior anchored
//      at 1.0 (derived purely from SpecMode draft physics) + Online Closed-Loop
//      Silicon Cost Calibrator C_live(B, K, ctx_tier, prob) with instant Step-1
//      scale anchoring, fast cold-start convergence, steady-state Winsorization,
//      and Weighted PAVA isotonic monotonicity projection (zero heap alloc!).
//   4. Unified K=0..kMaxSpecK support across ALL SpecModes & model families
//      with periodic lightweight probing out of K=0 so code recovery is instant.
//   5. Single-slot and batch-common K selection (`select_batch_k`) for Unified
//      HIPGraph execution, < 1 microsecond per decision, NaN/Inf-safe.
// ============================================================================

struct SlidingKConfig {
    ModelFamily      family         = ModelFamily::kUnknown;
    SpecMode         spec_mode      = SpecMode::kNone; // kDspark (parallel) | kMtp (sequential) | kNone (generic)
    int              max_slots      = kMaxBatchSize;
    int              max_spec_k     = kMaxSpecK;
    std::vector<int> allowed_k;      // empty -> derived from spec_mode / max_spec_k

    // Optional per-batch-bucket rung overrides (empty -> fall back to allowed_k)
    std::vector<int> allowed_k_b1;
    std::vector<int> allowed_k_b2;
    std::vector<int> allowed_k_b4p;
    std::vector<int> allowed_k_b8p;

    bool adaptive = true;            // false -> fixed-K mode returning fixed_k snapped to ladder
    int  fixed_k  = 0;               // used when adaptive == false

    // Native draft horizon before steeper tail decay + empirical tail hazard kicks in
    // (derived from spec_mode / max_spec_k).
    int native_horizon = 7;

    // Dual-timescale hierarchical hazard parameters
    double lambda_slow  = 0.90;
    double lambda_fast  = 0.60;
    double lambda_stale = 0.992;
    double prior_w      = 3.0;
    double pos_prior_w  = 2.0;
    double p_min        = 0.05;
    double p_max        = 0.992;
    std::array<double, 3> temp_prior_p = {0.82, 0.45, 0.35};

    // Right-censored geometric SPRT / CUSUM change-point parameters
    bool   enable_cusum = true;
    double cusum_delta  = 0.34;
    double cusum_h_up   = 4.8;
    double cusum_h_dn   = 4.8;

    // Asymmetric hysteresis, cooldown & K=0 periodic recovery probing
    double hyst_up             = 0.040;
    double hyst_dn             = 0.025;
    double burst_break_up      = 0.060;
    double burst_break_dn      = 0.035;
    int    cooldown_steps      = 4;
    int    zero_probe_interval = 8;  // 0 disables probing out of K=0

    // Online closed-loop hardware cost calibration + Weighted PAVA isotonic projection
    bool   enable_online_cost     = true;
    double cost_alpha_scale       = 0.15;
    double cost_alpha_k           = 0.25;
    double cost_blend_w           = 1.5;   // low prior weight for fast 3-5 step cold-start convergence
    double min_marginal_cost_frac = 0.015; // scale-invariant PAVA slope floor (fraction of K=0 cost per K)
    double min_marginal_ms_per_k  = 0.0;   // optional absolute ms/K floor (0 = pure scale-invariant frac)

    // Long-context relative cost adjustment above ctx_threshold (per 1M context tokens)
    int32_t ctx_threshold         = 32768;
    double  ctx_fixed_ms_per_1m   = 0.15;  // relative overhead fraction per 1M ctx tokens (0 disables)
    double  ctx_slope_ms_per_1m_k = 0.02;  // relative per-K overhead fraction per 1M ctx tokens

    // Optional user-supplied B=1 baseline cost prior for K=0..kMaxSpecK (entries <= 0 use dimensionless prior)
    std::array<double, kMaxSpecK + 1> custom_cost_b1_ms{};

    // Build a hardware-agnostic config purely from SpecMode & max_spec_k.
    static SlidingKConfig for_spec_mode(SpecMode mode,
                                        int max_spec_k = -1,
                                        int max_slots = kMaxBatchSize);

    // Compatibility helper mapping ModelFamily -> SpecMode and delegating to for_spec_mode().
    static SlidingKConfig for_family(ModelFamily family,
                                     int max_spec_k = -1,
                                     int max_slots = kMaxBatchSize);
};

struct SlidingKStats {
    int64_t  step_count        = 0;
    int64_t  observations      = 0;
    int      last_choice       = 0;
    uint64_t cusum_shifts_up   = 0;
    uint64_t cusum_shifts_dn   = 0;
    uint64_t cost_observations = 0;
    std::array<uint64_t, kMaxSpecK + 1> k_hist{};
};

class SlidingKController {
public:
    static constexpr int kMaxRungs      = kMaxSpecK + 1; // K in [0..kMaxSpecK]
    static constexpr int kNumBatchBkt   = 5;             // B buckets: 1, 2, 4, 8, 16+
    static constexpr int kNumCtxTiers   = 4;             // <=512, <=1024, <65536, >=65536
    static constexpr int kNumCostBkt    = kNumBatchBkt * kNumCtxTiers * 2;

    SlidingKController();
    explicit SlidingKController(const SlidingKConfig& cfg);

    // Initialize or reconfigure the controller (sanitizes all fields; NaN/Inf-safe).
    void init(const SlidingKConfig& cfg);

    // Reset per-slot Bayesian hazard, CUSUM, and probe state when a slot is freed/reused.
    void reset_slot(int slot);

    // Clear all slot state, online cost buckets, and telemetry statistics.
    void reset_all();

    // Optional per-slot context metadata (temperature for prior bucket, context length for
    // tier/linear overhead, force_k >= 0 to pin a specific K or < 0 for adaptive).
    void set_slot_context(int slot,
                          float temperature,
                          int32_t num_computed_tokens = 0,
                          int force_k = -1);

    // Select optimal K for a single slot given the current active batch size (thread-safe, <1 us).
    int select_k(int slot, int active_batch_size);

    // Select optimal common K across an active batch for unified HIPGraph (thread-safe, <1 us).
    int select_batch_k(const int* active_slots, int num_reqs);
    int select_batch_k(const int* active_slots, int num_reqs, int ctx_tier, bool all_greedy);

    // Strictly read-only mid-burst check: returns true if an active burst at `current_k`
    // should break early so the scheduler can switch K cleanly.
    bool should_break_burst(const int* active_slots,
                            int num_reqs,
                            int current_k,
                            int ctx_tier = -1,
                            bool all_greedy = true) const;

    // Record step verification outcome & optional measured step latency (ms) for a slot.
    // NaN/Inf-safe; invalid step_ms (<=0, NaN, Inf) skips cost update while still updating hazard.
    void observe(int slot, int k_used, int accepted_draft_tokens, double step_ms);

    // Direct batch-level GPU step latency feedback for the online PAVA cost calibrator.
    void observe_step_cost(int batch_size,
                           int k_used,
                           double step_ms,
                           int ctx_tier = 0,
                           bool all_greedy = true,
                           double ctx_scale_1m = 0.0);

    // Introspection & diagnostic helpers.
    double estimated_cost_ms(int batch_size,
                             int k,
                             int ctx_tier = 0,
                             bool all_greedy = true) const;

    void get_live_costs(int batch_size,
                        std::vector<int>& out_rungs,
                        std::vector<double>& out_costs,
                        int ctx_tier = 0,
                        bool all_greedy = true) const;

    double        estimated_accept_prob(int slot) const;
    SlidingKStats get_stats() const;
    const SlidingKConfig& config() const noexcept { return cfg_; }

private:
    struct RungList {
        std::array<int, kMaxRungs> vals{};
        int count = 0;
    };

    struct CostBucketState {
        double  scale   = 1.0; // learned physical ms scale factor (dimensionless 1.0 until anchored)
        int64_t scale_n = 0;
        std::array<double, kMaxRungs>  ewma_ms{};
        std::array<int32_t, kMaxRungs> obs_n{};
    };

    struct SlotState {
        double s_slow = 0.0;
        double f_slow = 0.0;
        double s_fast = 0.0;
        double f_fast = 0.0;
        std::array<double, kMaxSpecK + 2> h_succ{};
        std::array<double, kMaxSpecK + 2> h_fail{};
        double  cusum_up = 0.0;
        double  cusum_dn = 0.0;
        int32_t steps = 0;
        int32_t streak_full = 0;
        bool    just_shifted = false;

        // K=0 recovery probe tracking
        int32_t zero_k_streak = 0;
        int32_t probe_followup = 0;

        // Per-slot context & hysteresis state
        int     temp_bucket = 0;       // 0 (T<=0.01), 1 (T<0.9), 2 (T>=0.9)
        int32_t num_computed_tokens = 0;
        int     force_k = -1;          // <0 adaptive, >=0 fixed override
        int     last_k = -1;           // -1 = unset
        int64_t last_change_step = -100;
        int     last_batch_size = 1;
        bool    last_all_greedy = true;

        void reset() noexcept {
            s_slow = 0.0;
            f_slow = 0.0;
            s_fast = 0.0;
            f_fast = 0.0;
            h_succ.fill(0.0);
            h_fail.fill(0.0);
            cusum_up = 0.0;
            cusum_dn = 0.0;
            steps = 0;
            streak_full = 0;
            just_shifted = false;
            zero_k_streak = 0;
            probe_followup = 0;
            temp_bucket = 0;
            num_computed_tokens = 0;
            force_k = -1;
            last_k = -1;
            last_change_step = -100;
            last_batch_size = 1;
            last_all_greedy = true;
        }
    };

    static int batch_bucket_idx(int batch_size) noexcept;
    static int temp_bucket_of(float temperature) noexcept;
    static int ctx_tier_of_tokens(int32_t max_tokens) noexcept;
    static int cost_bucket_index(int bb_idx, int ctx_tier, bool is_prob) noexcept;
    static RungList sanitize_rungs(const std::vector<int>& raw, int max_spec_k);

    void init_analytical_cost_priors_locked();
    const RungList& rungs_for_batch_locked(int batch_size) const noexcept;
    int first_positive_rung_locked(const RungList& rl) const noexcept;
    int snap_to_rungs_locked(const RungList& rl, int target_k) const noexcept;

    double prior_cost_rel_locked(int bb_idx, int ctx_tier, bool is_prob, int k) const noexcept;
    double ctx_overhead_mult_locked(double ctx_scale_1m, int k) const noexcept;
    void observe_step_cost_locked(int batch_size,
                                  int k_used,
                                  double step_ms,
                                  int ctx_tier,
                                  bool all_greedy,
                                  double ctx_scale_1m) noexcept;
    void compute_live_costs_locked(int batch_size,
                                   int ctx_tier,
                                   bool is_prob,
                                   double ctx_scale_1m,
                                   const RungList& rl,
                                   std::array<double, kMaxRungs>& out_costs) const noexcept;

    double base_p_locked(const SlotState& st) const noexcept;
    void q_vec_locked(const SlotState& st,
                      int max_k,
                      std::array<double, kMaxSpecK + 1>& qs) const noexcept;
    void batch_scores_locked(const int* slots,
                             int num_slots,
                             int effective_batch_size,
                             const RungList& rl,
                             int ctx_tier,
                             bool is_prob,
                             double ctx_scale_1m,
                             std::array<double, kMaxRungs>& out_scores) const noexcept;

    void record_choice_locked(int k) noexcept;

    SlidingKConfig cfg_;
    RungList rungs_default_;
    RungList rungs_b1_;
    RungList rungs_b2_;
    RungList rungs_b4p_;
    RungList rungs_b8p_;

    // Dimensionless analytical relative cost model anchored at prior_cost_rel_[0][0] == 1.0
    std::array<std::array<double, kMaxRungs>, kNumBatchBkt> prior_cost_rel_{};
    std::array<double, kNumCtxTiers> prior_tier_mult_ = {1.00, 1.04, 1.18, 1.35};
    double prior_prob_mult_ = 1.15;

    // Per-slot & global runtime state (zero dynamic allocation on hot path!)
    std::vector<SlotState> slots_;
    std::array<double, 3> temp_prior_p_ = {0.82, 0.45, 0.35};
    std::array<double, kMaxSpecK + 2> tail_succ_{};
    std::array<double, kMaxSpecK + 2> tail_fail_{};
    std::array<CostBucketState, kNumCostBkt> cost_buckets_{};
    double  global_scale_ms_ = 1.0; // controller-wide silicon ms anchor (1.0 dimensionless until Step 1)
    int64_t global_scale_n_  = 0;

    // Global batch hysteresis & telemetry
    int64_t step_count_             = 0;
    int64_t observations_           = 0;
    int     last_choice_            = 0;
    int     last_batch_k_           = -1;
    int64_t last_batch_change_step_ = -100;
    uint64_t cusum_shifts_up_       = 0;
    uint64_t cusum_shifts_dn_       = 0;
    uint64_t cost_observations_     = 0;
    std::array<uint64_t, kMaxRungs> k_hist_{};

    mutable std::mutex mu_;
};

} // namespace sybila
