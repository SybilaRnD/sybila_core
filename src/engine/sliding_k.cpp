#include "sybila/sliding_k.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace sybila {

namespace {

inline double safe_clamp(double v, double lo, double hi, double fallback) noexcept {
    if (!std::isfinite(v)) return fallback;
    return std::clamp(v, lo, hi);
}

inline double safe_nonneg(double v, double fallback) noexcept {
    if (!std::isfinite(v)) return fallback;
    return (v < 0.0) ? 0.0 : v;
}

inline SpecMode infer_spec_mode(ModelFamily family) noexcept {
    switch (family) {
        case ModelFamily::kDsv41:     return SpecMode::kDspark;
        case ModelFamily::kQwen4:
        case ModelFamily::kNemoChonk: return SpecMode::kMtp;
        case ModelFamily::kUnknown:
        default:                      return SpecMode::kNone;
    }
}

} // namespace

// ============================================================================
// Hardware- & Model-Agnostic SlidingKConfig Presets
// ============================================================================

SlidingKConfig SlidingKConfig::for_spec_mode(SpecMode mode, int max_spec_k, int max_slots) {
    SlidingKConfig cfg;
    cfg.spec_mode = mode;
    cfg.max_slots = std::clamp(max_slots, 1, 4096);

    switch (mode) {
        case SpecMode::kDspark:
            // Parallel block-noise drafter: compact sparse ladder up to native block horizon
            cfg.max_spec_k = (max_spec_k >= 0) ? std::clamp(max_spec_k, 0, kMaxSpecK) : 7;
            cfg.allowed_k = {0, 2, 3, 5, 7};
            if (cfg.max_spec_k > 7) {
                for (int k = 8; k <= cfg.max_spec_k; ++k) {
                    cfg.allowed_k.push_back(k);
                }
            }
            cfg.native_horizon = 7;
            break;

        case SpecMode::kMtp:
            // Autoregressive sequential MTP-K drafter: dense low-K ladder
            cfg.max_spec_k = (max_spec_k >= 0) ? std::clamp(max_spec_k, 0, kMaxSpecK) : 3;
            cfg.allowed_k = {0, 1, 2, 3};
            if (cfg.max_spec_k > 3) {
                for (int k = 4; k <= cfg.max_spec_k; ++k) {
                    cfg.allowed_k.push_back(k);
                }
            }
            cfg.native_horizon = 3;
            break;

        case SpecMode::kNone:
        default:
            cfg.max_spec_k = (max_spec_k >= 0) ? std::clamp(max_spec_k, 0, kMaxSpecK) : 7;
            cfg.allowed_k = {0, 1, 2, 3, 5, 7};
            if (cfg.max_spec_k > 7) {
                for (int k = 8; k <= cfg.max_spec_k; ++k) {
                    cfg.allowed_k.push_back(k);
                }
            }
            cfg.native_horizon = std::clamp(cfg.max_spec_k, 1, 7);
            break;
    }

    // Filter default ladder cleanly against max_spec_k
    std::vector<int> filtered;
    filtered.reserve(cfg.allowed_k.size());
    for (int k : cfg.allowed_k) {
        if (k >= 0 && k <= cfg.max_spec_k) {
            filtered.push_back(k);
        }
    }
    if (filtered.empty()) filtered.push_back(0);
    cfg.allowed_k = std::move(filtered);
    return cfg;
}

SlidingKConfig SlidingKConfig::for_family(ModelFamily family, int max_spec_k, int max_slots) {
    SlidingKConfig cfg = for_spec_mode(infer_spec_mode(family), max_spec_k, max_slots);
    cfg.family = family;
    return cfg;
}

// ============================================================================
// SlidingKController Implementation
// ============================================================================

SlidingKController::SlidingKController() {
    init(SlidingKConfig::for_spec_mode(SpecMode::kNone));
}

SlidingKController::SlidingKController(const SlidingKConfig& cfg) {
    init(cfg);
}

int SlidingKController::batch_bucket_idx(int batch_size) noexcept {
    if (batch_size <= 1) return 0; // B=1
    if (batch_size == 2) return 1; // B=2
    if (batch_size <= 4) return 2; // B=4
    if (batch_size <= 8) return 3; // B=8
    return 4;                      // B=16+
}

int SlidingKController::temp_bucket_of(float temperature) noexcept {
    if (!std::isfinite(temperature) || temperature <= 0.01f) return 0;
    return (temperature < 0.9f) ? 1 : 2;
}

int SlidingKController::ctx_tier_of_tokens(int32_t max_tokens) noexcept {
    if (max_tokens >= 65536) return 3;
    if (max_tokens <= 512) return 0;
    if (max_tokens <= 1024) return 1;
    return 2;
}

int SlidingKController::cost_bucket_index(int bb_idx, int ctx_tier, bool is_prob) noexcept {
    const int b = std::clamp(bb_idx, 0, kNumBatchBkt - 1);
    const int t = std::clamp(ctx_tier, 0, kNumCtxTiers - 1);
    const int p = is_prob ? 1 : 0;
    return ((b * kNumCtxTiers) + t) * 2 + p;
}

SlidingKController::RungList SlidingKController::sanitize_rungs(
    const std::vector<int>& raw, int max_spec_k) {
    RungList out{};
    std::array<bool, kMaxRungs> present{};
    const int hi = std::clamp(max_spec_k, 0, kMaxSpecK);
    for (int k : raw) {
        if (k >= 0 && k <= hi) {
            present[static_cast<size_t>(k)] = true;
        }
    }
    for (int k = 0; k <= hi; ++k) {
        if (present[static_cast<size_t>(k)]) {
            out.vals[static_cast<size_t>(out.count++)] = k;
        }
    }
    return out;
}

void SlidingKController::init_analytical_cost_priors_locked() {
    // Hardware- & model-agnostic dimensionless analytical cost prior anchored at
    // prior_cost_rel_[B=1][K=0] == 1.0! Depends ONLY on SpecMode draft execution physics:
    //   - Batch scaling: memory-BW bound at B=1, sub-linear compute growth across B=2,4,8,16.
    //   - SpecMode::kDspark (parallel block-noise): one fixed draft-pass fraction + gentle
    //     per-token verify marginal slope.
    //   - SpecMode::kMtp / kNone (autoregressive sequential): linear per-K marginal slope.
    // Because scoring optimizes E[tokens|K] / C(B,K), cold-start K selection is 100%
    // scale-invariant, and the very first measured step_ms immediately anchors physical ms!
    static constexpr std::array<double, kNumBatchBkt> kBucketB = {1.0, 2.0, 4.0, 8.0, 16.0};
    const bool parallel_draft = (cfg_.spec_mode == SpecMode::kDspark);

    prior_tier_mult_ = {1.00, 1.04, 1.18, 1.35};
    prior_prob_mult_ = 1.15;

    for (int bb = 0; bb < kNumBatchBkt; ++bb) {
        const double b = kBucketB[static_cast<size_t>(bb)];
        const double log2_b = static_cast<double>(bb); // kBucketB = {1,2,4,8,16} -> exact integer log2(b)
        const double base_b = (b > 1.0) ? (1.0 + 0.14 * std::pow(b - 1.0, 0.85)) : 1.0;

        const double fixed_draft_frac = parallel_draft ? 0.10 : 0.0;
        const double slope_k = parallel_draft
                                   ? (0.060 * (1.0 + 0.15 * log2_b))
                                   : (0.125 * (1.0 + 0.12 * log2_b));

        prior_cost_rel_[static_cast<size_t>(bb)][0] = base_b;
        for (int k = 1; k <= kMaxSpecK; ++k) {
            const double mult = 1.0 + fixed_draft_frac + slope_k * static_cast<double>(k);
            prior_cost_rel_[static_cast<size_t>(bb)][static_cast<size_t>(k)] = base_b * mult;
        }
    }

    // Optional explicit B=1 custom prior overrides (if provided, scale higher buckets proportionally)
    for (int k = 0; k <= kMaxSpecK; ++k) {
        const double custom = cfg_.custom_cost_b1_ms[static_cast<size_t>(k)];
        if (std::isfinite(custom) && custom > 0.05) {
            const double orig_b1 = std::max(prior_cost_rel_[0][static_cast<size_t>(k)], 0.1);
            const double ratio = custom / orig_b1;
            prior_cost_rel_[0][static_cast<size_t>(k)] = custom;
            for (int bb = 1; bb < kNumBatchBkt; ++bb) {
                prior_cost_rel_[static_cast<size_t>(bb)][static_cast<size_t>(k)] *= ratio;
            }
        }
    }
}

void SlidingKController::init(const SlidingKConfig& raw_cfg) {
    std::lock_guard<std::mutex> lk(mu_);

    cfg_ = raw_cfg;
    if (cfg_.spec_mode == SpecMode::kNone && cfg_.family != ModelFamily::kUnknown) {
        cfg_.spec_mode = infer_spec_mode(cfg_.family);
    }

    cfg_.max_slots = std::clamp(cfg_.max_slots, 1, 4096);
    cfg_.max_spec_k = std::clamp(cfg_.max_spec_k, 0, kMaxSpecK);
    cfg_.native_horizon = std::clamp(cfg_.native_horizon, 1, kMaxSpecK);

    // Sanitize all floating-point parameters so NaN/Inf/inverted bounds can never cause UB
    cfg_.p_min = safe_clamp(cfg_.p_min, 1e-4, 0.99, 0.05);
    cfg_.p_max = safe_clamp(cfg_.p_max, cfg_.p_min, 0.9999, std::max(cfg_.p_min, 0.992));
    cfg_.lambda_slow = safe_clamp(cfg_.lambda_slow, 0.50, 0.999, 0.90);
    cfg_.lambda_fast = safe_clamp(cfg_.lambda_fast, 0.10, 0.95, 0.60);
    cfg_.lambda_stale = safe_clamp(cfg_.lambda_stale, 0.50, 1.0, 0.992);
    cfg_.prior_w = safe_clamp(cfg_.prior_w, 0.1, 64.0, 3.0);
    cfg_.pos_prior_w = safe_clamp(cfg_.pos_prior_w, 0.1, 32.0, 2.0);
    cfg_.temp_prior_p[0] = safe_clamp(cfg_.temp_prior_p[0], cfg_.p_min, cfg_.p_max, 0.82);
    cfg_.temp_prior_p[1] = safe_clamp(cfg_.temp_prior_p[1], cfg_.p_min, cfg_.p_max, 0.45);
    cfg_.temp_prior_p[2] = safe_clamp(cfg_.temp_prior_p[2], cfg_.p_min, cfg_.p_max, 0.35);

    cfg_.cusum_delta = safe_clamp(cfg_.cusum_delta, 0.08, 0.60, 0.34);
    cfg_.cusum_h_up = safe_clamp(cfg_.cusum_h_up, 1.0, 20.0, 4.8);
    cfg_.cusum_h_dn = safe_clamp(cfg_.cusum_h_dn, 1.0, 20.0, 4.8);

    cfg_.hyst_up = safe_clamp(cfg_.hyst_up, 0.0, 0.5, 0.040);
    cfg_.hyst_dn = safe_clamp(cfg_.hyst_dn, 0.0, 0.5, 0.025);
    cfg_.burst_break_up = safe_clamp(cfg_.burst_break_up, 0.0, 0.5, 0.060);
    cfg_.burst_break_dn = safe_clamp(cfg_.burst_break_dn, 0.0, 0.5, 0.035);
    cfg_.cooldown_steps = std::clamp(cfg_.cooldown_steps, 0, 64);
    cfg_.zero_probe_interval = std::clamp(cfg_.zero_probe_interval, 0, 1024);

    cfg_.cost_alpha_scale = safe_clamp(cfg_.cost_alpha_scale, 0.01, 0.8, 0.15);
    cfg_.cost_alpha_k = safe_clamp(cfg_.cost_alpha_k, 0.01, 0.8, 0.25);
    cfg_.cost_blend_w = safe_clamp(cfg_.cost_blend_w, 0.1, 64.0, 1.5);
    cfg_.min_marginal_cost_frac = safe_clamp(cfg_.min_marginal_cost_frac, 0.0, 0.5, 0.015);
    cfg_.min_marginal_ms_per_k = safe_clamp(cfg_.min_marginal_ms_per_k, 0.0, 50.0, 0.0);

    cfg_.ctx_threshold = std::max<int32_t>(0, cfg_.ctx_threshold);
    cfg_.ctx_fixed_ms_per_1m = safe_nonneg(cfg_.ctx_fixed_ms_per_1m, 0.15);
    cfg_.ctx_slope_ms_per_1m_k = safe_nonneg(cfg_.ctx_slope_ms_per_1m_k, 0.02);

    // Populate default allowed_k ladder if empty
    std::vector<int> base_rungs = cfg_.allowed_k;
    if (base_rungs.empty()) {
        const SlidingKConfig preset =
            SlidingKConfig::for_spec_mode(cfg_.spec_mode, cfg_.max_spec_k, cfg_.max_slots);
        base_rungs = preset.allowed_k;
    }

    rungs_default_ = sanitize_rungs(base_rungs, cfg_.max_spec_k);
    if (rungs_default_.count == 0) {
        rungs_default_.vals[0] = 0;
        rungs_default_.count = 1;
        if (cfg_.max_spec_k > 0) {
            rungs_default_.vals[1] = std::min(cfg_.max_spec_k, 3);
            rungs_default_.count = 2;
        }
    }
    cfg_.allowed_k.assign(rungs_default_.vals.begin(),
                          rungs_default_.vals.begin() + rungs_default_.count);

    rungs_b1_ = sanitize_rungs(cfg_.allowed_k_b1, cfg_.max_spec_k);
    rungs_b2_ = sanitize_rungs(cfg_.allowed_k_b2, cfg_.max_spec_k);
    rungs_b4p_ = sanitize_rungs(cfg_.allowed_k_b4p, cfg_.max_spec_k);
    rungs_b8p_ = sanitize_rungs(cfg_.allowed_k_b8p, cfg_.max_spec_k);

    cfg_.fixed_k = std::clamp(cfg_.fixed_k, 0, cfg_.max_spec_k);

    init_analytical_cost_priors_locked();

    slots_.assign(static_cast<size_t>(cfg_.max_slots), SlotState{});
    for (auto& sl : slots_) {
        sl.reset();
    }
    temp_prior_p_ = cfg_.temp_prior_p;
    tail_succ_.fill(0.0);
    tail_fail_.fill(0.0);
    for (auto& cb : cost_buckets_) {
        cb = CostBucketState{};
    }
    global_scale_ms_ = 1.0;
    global_scale_n_ = 0;

    step_count_ = 0;
    observations_ = 0;
    last_choice_ = rungs_default_.vals[0];
    last_batch_k_ = -1;
    last_batch_change_step_ = -static_cast<int64_t>(cfg_.cooldown_steps) - 1;
    cusum_shifts_up_ = 0;
    cusum_shifts_dn_ = 0;
    cost_observations_ = 0;
    k_hist_.fill(0ULL);
}

void SlidingKController::reset_slot(int slot) {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= static_cast<int>(slots_.size())) return;
    slots_[static_cast<size_t>(slot)].reset();
}

void SlidingKController::reset_all() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& sl : slots_) {
        sl.reset();
    }
    temp_prior_p_ = cfg_.temp_prior_p;
    tail_succ_.fill(0.0);
    tail_fail_.fill(0.0);
    for (auto& cb : cost_buckets_) {
        cb = CostBucketState{};
    }
    global_scale_ms_ = 1.0;
    global_scale_n_ = 0;
    step_count_ = 0;
    observations_ = 0;
    last_choice_ = (rungs_default_.count > 0) ? rungs_default_.vals[0] : 0;
    last_batch_k_ = -1;
    last_batch_change_step_ = -static_cast<int64_t>(cfg_.cooldown_steps) - 1;
    cusum_shifts_up_ = 0;
    cusum_shifts_dn_ = 0;
    cost_observations_ = 0;
    k_hist_.fill(0ULL);
}

void SlidingKController::set_slot_context(int slot,
                                          float temperature,
                                          int32_t num_computed_tokens,
                                          int force_k) {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= static_cast<int>(slots_.size())) return;
    SlotState& st = slots_[static_cast<size_t>(slot)];
    st.temp_bucket = temp_bucket_of(temperature);
    st.num_computed_tokens = std::max<int32_t>(0, num_computed_tokens);
    st.force_k = (force_k >= 0) ? std::clamp(force_k, 0, cfg_.max_spec_k) : -1;
}

const SlidingKController::RungList& SlidingKController::rungs_for_batch_locked(
    int batch_size) const noexcept {
    if (batch_size <= 1) {
        return (rungs_b1_.count > 0) ? rungs_b1_ : rungs_default_;
    }
    if (batch_size == 2) {
        return (rungs_b2_.count > 0) ? rungs_b2_ : rungs_default_;
    }
    if (batch_size >= 8) {
        if (rungs_b8p_.count > 0) return rungs_b8p_;
    }
    if (rungs_b4p_.count > 0) return rungs_b4p_;
    return rungs_default_;
}

int SlidingKController::first_positive_rung_locked(const RungList& rl) const noexcept {
    for (int i = 0; i < rl.count; ++i) {
        if (rl.vals[static_cast<size_t>(i)] > 0) {
            return rl.vals[static_cast<size_t>(i)];
        }
    }
    return 0;
}

int SlidingKController::snap_to_rungs_locked(const RungList& rl, int target_k) const noexcept {
    if (rl.count <= 0) return 0;
    int chosen = rl.vals[0];
    for (int i = 0; i < rl.count; ++i) {
        const int r = rl.vals[static_cast<size_t>(i)];
        if (r <= target_k) chosen = r;
    }
    return chosen;
}

// ============================================================================
// Online Closed-Loop Hardware Cost Calibration + Weighted PAVA Projection
// ============================================================================

double SlidingKController::prior_cost_rel_locked(int bb_idx,
                                                 int ctx_tier,
                                                 bool is_prob,
                                                 int k) const noexcept {
    const int b = std::clamp(bb_idx, 0, kNumBatchBkt - 1);
    const int t = std::clamp(ctx_tier, 0, kNumCtxTiers - 1);
    const int ki = std::clamp(k, 0, kMaxSpecK);
    double rel = prior_cost_rel_[static_cast<size_t>(b)][static_cast<size_t>(ki)];
    rel *= prior_tier_mult_[static_cast<size_t>(t)];
    if (is_prob) {
        rel *= prior_prob_mult_;
    }
    return std::max(rel, 0.1);
}

double SlidingKController::ctx_overhead_mult_locked(double ctx_scale_1m, int k) const noexcept {
    if (!std::isfinite(ctx_scale_1m) || ctx_scale_1m <= 0.0) return 1.0;
    const double frac = cfg_.ctx_fixed_ms_per_1m +
                        cfg_.ctx_slope_ms_per_1m_k * static_cast<double>(std::max(0, k));
    return 1.0 + ctx_scale_1m * std::max(0.0, frac);
}

void SlidingKController::observe_step_cost_locked(int batch_size,
                                                  int k_used,
                                                  double step_ms,
                                                  int ctx_tier,
                                                  bool all_greedy,
                                                  double ctx_scale_1m) noexcept {
    if (!cfg_.enable_online_cost) return;
    if (k_used < 0 || k_used > kMaxSpecK) return;
    if (!std::isfinite(step_ms) || step_ms <= 0.05 || step_ms > 5000.0) return;

    const int bb = batch_bucket_idx(batch_size);
    const int ti = std::clamp(ctx_tier, 0, kNumCtxTiers - 1);
    const bool is_prob = !all_greedy;

    // Strip proportional long-context overhead so bucket costs remain comparable across lengths
    // and strictly positive for any GPU speed (0.1 ms .. 5000 ms).
    const double base_ms = step_ms / ctx_overhead_mult_locked(ctx_scale_1m, k_used);
    if (!std::isfinite(base_ms) || base_ms <= 0.05) return;

    CostBucketState& st = cost_buckets_[static_cast<size_t>(cost_bucket_index(bb, ti, is_prob))];
    const double r0 = prior_cost_rel_locked(bb, ti, is_prob, k_used);
    const size_t ku = static_cast<size_t>(k_used);
    const int32_t nk = st.obs_n[ku];

    // Adaptive Winsorization:
    //   - Very first observation on the controller (scale_n == 0 && global_scale_n_ == 0):
    //     anchor directly to true physical silicon ms with ZERO clamp (0.05 ms .. 5000 ms)!
    //   - First visit to a new (B, tier) bucket once silicon speed is known (global_scale_n_ > 0):
    //     generous [0.20x, 5.0x] band around global_scale_ms_ * r0 so genuine compute/ctx cliffs
    //     snap immediately while transient OS/thermal spikes cannot poison the new bucket or global anchor!
    //   - First visit to rung K inside a calibrated bucket (nk == 0): [0.25x, 4.0x] band.
    //   - Warmup (nk < 4): moderate [0.45x, 2.2x] band with fast 1/(nk+1) sample-mean convergence.
    //   - Steady state (nk >= 4): tight [0.65x, 1.35x] band resisting glitch spikes!
    double ms_c = base_ms;
    if (st.scale_n > 0) {
        const double cur_est = (nk > 0) ? st.ewma_ms[ku] : (st.scale * r0);
        if (nk == 0) {
            ms_c = std::clamp(base_ms, 0.25 * cur_est, 4.00 * cur_est);
        } else if (nk < 4) {
            ms_c = std::clamp(base_ms, 0.45 * cur_est, 2.20 * cur_est);
        } else {
            ms_c = std::clamp(base_ms, 0.65 * cur_est, 1.35 * cur_est);
        }
    } else if (global_scale_n_ > 0) {
        const double cur_est = std::max(0.05, global_scale_ms_ * r0);
        ms_c = std::clamp(base_ms, 0.20 * cur_est, 5.00 * cur_est);
    }

    // 1. Bucket physical ms scale factor (propagates silicon speed to ALL unvisited rungs!)
    const double ratio = std::clamp(ms_c / std::max(r0, 1e-3), 0.05, 5000.0);
    if (st.scale_n == 0) {
        st.scale = ratio;
    } else {
        const double a_s = std::max(cfg_.cost_alpha_scale,
                                    1.0 / static_cast<double>(st.scale_n + 1));
        st.scale = (1.0 - a_s) * st.scale + a_s * ratio;
    }
    st.scale_n += 1;

    // Update controller-wide silicon ms anchor so unvisited (B, tier) buckets inherit GPU speed
    if (global_scale_n_ == 0) {
        global_scale_ms_ = ratio;
    } else {
        const double a_g = std::max(cfg_.cost_alpha_scale,
                                    1.0 / static_cast<double>(global_scale_n_ + 1));
        global_scale_ms_ = (1.0 - a_g) * global_scale_ms_ + a_g * ratio;
    }
    global_scale_n_ += 1;

    // 2. Per-K empirical EWMA (fast sample-mean convergence on first 3-4 obs, then EWMA)
    if (nk == 0) {
        st.ewma_ms[ku] = ms_c;
    } else {
        const double a_k = std::max(cfg_.cost_alpha_k,
                                    1.0 / static_cast<double>(nk + 1));
        st.ewma_ms[ku] = (1.0 - a_k) * st.ewma_ms[ku] + a_k * ms_c;
    }
    st.obs_n[ku] = nk + 1;
    cost_observations_ += 1;
}

void SlidingKController::observe_step_cost(int batch_size,
                                           int k_used,
                                           double step_ms,
                                           int ctx_tier,
                                           bool all_greedy,
                                           double ctx_scale_1m) {
    std::lock_guard<std::mutex> lk(mu_);
    observe_step_cost_locked(batch_size, k_used, step_ms, ctx_tier, all_greedy, ctx_scale_1m);
}

void SlidingKController::compute_live_costs_locked(
    int batch_size,
    int ctx_tier,
    bool is_prob,
    double ctx_scale_1m,
    const RungList& rl,
    std::array<double, kMaxRungs>& out_costs) const noexcept {
    const int bb = batch_bucket_idx(batch_size);
    const int ti = std::clamp(ctx_tier, 0, kNumCtxTiers - 1);
    const int nr = std::clamp(rl.count, 0, kMaxRungs);

    const CostBucketState& cb =
        cost_buckets_[static_cast<size_t>(cost_bucket_index(bb, ti, is_prob))];
    const bool use_bucket = cfg_.enable_online_cost && (cb.scale_n > 0);
    const double eff_scale = use_bucket
                                 ? cb.scale
                                 : ((cfg_.enable_online_cost && global_scale_n_ > 0)
                                        ? global_scale_ms_
                                        : 1.0);

    struct PavaBlock {
        double sum_wy = 0.0;
        double sum_w  = 0.0;
        int    i0     = 0;
        int    i1     = 0;
    };
    std::array<PavaBlock, kMaxRungs> blocks{};
    int n_blocks = 0;

    // Scale-invariant minimum marginal cost slope (adapts automatically from 1ms to 100ms GPUs!)
    const double base_k0_est = std::max(0.05, eff_scale * prior_cost_rel_locked(bb, ti, is_prob, 0));
    const double eps = std::max(cfg_.min_marginal_ms_per_k,
                                cfg_.min_marginal_cost_frac * base_k0_est);

    for (int idx = 0; idx < nr; ++idx) {
        const int k = rl.vals[static_cast<size_t>(idx)];
        const double prior_scaled = eff_scale * prior_cost_rel_locked(bb, ti, is_prob, k);
        double raw = prior_scaled;
        double w = 1.0;

        if (use_bucket) {
            const int32_t nk = (k >= 0 && k <= kMaxSpecK)
                                   ? cb.obs_n[static_cast<size_t>(k)]
                                   : 0;
            if (nk > 0) {
                const double n_eff = std::min(static_cast<double>(nk), 16.0);
                raw = (n_eff * cb.ewma_ms[static_cast<size_t>(k)] +
                       cfg_.cost_blend_w * prior_scaled) /
                      (n_eff + cfg_.cost_blend_w);
                w = 1.0 + n_eff;
            }
        }
        raw = std::max(raw, 0.05);

        // Weighted Pool Adjacent Violators Algorithm (PAVA) on residual `y = raw - eps * k`.
        // Guarantees C(k_{j+1}) >= C(k_j) + eps * (k_{j+1} - k_j) with zero heap allocations!
        const double y = raw - eps * static_cast<double>(k);
        blocks[static_cast<size_t>(n_blocks++)] = PavaBlock{w * y, w, idx, idx};
        while (n_blocks >= 2) {
            PavaBlock& b1 = blocks[static_cast<size_t>(n_blocks - 2)];
            PavaBlock& b2 = blocks[static_cast<size_t>(n_blocks - 1)];
            if ((b1.sum_wy / b1.sum_w) > (b2.sum_wy / b2.sum_w)) {
                b1.sum_wy += b2.sum_wy;
                b1.sum_w += b2.sum_w;
                b1.i1 = b2.i1;
                --n_blocks;
            } else {
                break;
            }
        }
    }

    for (int bi = 0; bi < n_blocks; ++bi) {
        const PavaBlock& blk = blocks[static_cast<size_t>(bi)];
        const double val = std::max(0.05, blk.sum_wy / blk.sum_w);
        for (int idx = blk.i0; idx <= blk.i1; ++idx) {
            const int k = rl.vals[static_cast<size_t>(idx)];
            const double c = (val + eps * static_cast<double>(k)) *
                             ctx_overhead_mult_locked(ctx_scale_1m, k);
            out_costs[static_cast<size_t>(idx)] = std::max(c, 0.05);
        }
    }
}

// ============================================================================
// Wave 21 Dual-Timescale Hierarchical Hazard + SPRT/CUSUM Estimator
// ============================================================================

double SlidingKController::base_p_locked(const SlotState& st) const noexcept {
    const int tbi = std::clamp(st.temp_bucket, 0, 2);
    const double p0 = std::clamp(temp_prior_p_[static_cast<size_t>(tbi)],
                                 cfg_.p_min, cfg_.p_max);
    if (st.steps == 0) return p0;
    const double denom = st.s_slow + st.f_slow + cfg_.prior_w;
    const double p = (denom > 1e-6) ? ((st.s_slow + cfg_.prior_w * p0) / denom) : p0;
    return std::clamp(p, cfg_.p_min, cfg_.p_max);
}

void SlidingKController::q_vec_locked(const SlotState& st,
                                      int max_k,
                                      std::array<double, kMaxSpecK + 1>& qs) const noexcept {
    const double p_base = base_p_locked(st);
    const bool has_obs = (st.steps > 0);

    // Gentle decay within native draft horizon; steeper + empirical tail hazard beyond horizon
    const double decay_in = std::clamp(1.0 - 0.14 * (1.0 - p_base), 0.95, 0.994);
    const double decay_out = std::clamp(1.0 - 0.55 * (1.0 - p_base), 0.72, 0.960);

    qs[0] = 0.0;
    const int lim = std::clamp(max_k, 0, kMaxSpecK);
    if (lim <= 0) return;

    const int in_lim = std::min(lim, cfg_.native_horizon);
    double q_prev = p_base;

    if (!has_obs) {
        for (int i = 1; i <= in_lim; ++i) {
            const double p_prior = (i == 1)
                                       ? p_base
                                       : std::clamp(q_prev * decay_in, cfg_.p_min, cfg_.p_max);
            qs[static_cast<size_t>(i)] = p_prior;
            q_prev = p_prior;
        }
        for (int i = in_lim + 1; i <= lim; ++i) {
            double p_prior = std::clamp(q_prev * decay_out, cfg_.p_min, cfg_.p_max);
            const double ts = tail_succ_[static_cast<size_t>(i)];
            const double tf = tail_fail_[static_cast<size_t>(i)];
            if (ts + tf > 1e-6) {
                p_prior = std::clamp((ts + 1.5 * p_prior) / (ts + tf + 1.5),
                                     cfg_.p_min, cfg_.p_max);
            }
            qs[static_cast<size_t>(i)] = p_prior;
            q_prev = p_prior;
        }
        return;
    }

    const double pos_w = cfg_.pos_prior_w;
    for (int i = 1; i <= in_lim; ++i) {
        const double p_prior = (i == 1)
                                   ? p_base
                                   : std::clamp(q_prev * decay_in, cfg_.p_min, cfg_.p_max);
        const double s = st.h_succ[static_cast<size_t>(i)];
        const double f = st.h_fail[static_cast<size_t>(i)];
        const double qi = std::clamp((s + pos_w * p_prior) / (s + f + pos_w),
                                     cfg_.p_min, cfg_.p_max);
        qs[static_cast<size_t>(i)] = qi;
        q_prev = qi;
    }
    for (int i = in_lim + 1; i <= lim; ++i) {
        double p_prior = std::clamp(q_prev * decay_out, cfg_.p_min, cfg_.p_max);
        const double ts = tail_succ_[static_cast<size_t>(i)];
        const double tf = tail_fail_[static_cast<size_t>(i)];
        if (ts + tf > 1e-6) {
            p_prior = std::clamp((ts + 1.5 * p_prior) / (ts + tf + 1.5),
                                 cfg_.p_min, cfg_.p_max);
        }
        const double s = st.h_succ[static_cast<size_t>(i)];
        const double f = st.h_fail[static_cast<size_t>(i)];
        const double qi = std::clamp((s + pos_w * p_prior) / (s + f + pos_w),
                                     cfg_.p_min, cfg_.p_max);
        qs[static_cast<size_t>(i)] = qi;
        q_prev = qi;
    }
}

void SlidingKController::batch_scores_locked(
    const int* active_slots,
    int num_slots,
    int effective_batch_size,
    const RungList& rl,
    int ctx_tier,
    bool is_prob,
    double ctx_scale_1m,
    std::array<double, kMaxRungs>& out_scores) const noexcept {
    const int nr = std::clamp(rl.count, 0, kMaxRungs);
    if (nr <= 0) return;

    const int max_r = rl.vals[static_cast<size_t>(nr - 1)];

    std::array<double, kMaxRungs> costs{};
    compute_live_costs_locked(effective_batch_size, ctx_tier, is_prob, ctx_scale_1m, rl, costs);

    std::array<double, kMaxRungs> e_tot{};
    std::array<double, kMaxSpecK + 1> qs{};

    for (int s_idx = 0; s_idx < num_slots; ++s_idx) {
        const SlotState& st = slots_[static_cast<size_t>(active_slots[s_idx])];
        q_vec_locked(st, max_r, qs);

        int r_idx = 0;
        if (r_idx < nr && rl.vals[static_cast<size_t>(r_idx)] == 0) {
            e_tot[static_cast<size_t>(r_idx)] += 1.0;
            ++r_idx;
        }

        double surv = 1.0;
        double acc_sum = 1.0;
        for (int i = 1; i <= max_r && r_idx < nr; ++i) {
            surv *= qs[static_cast<size_t>(i)];
            acc_sum += surv;
            while (r_idx < nr && rl.vals[static_cast<size_t>(r_idx)] == i) {
                e_tot[static_cast<size_t>(r_idx)] += acc_sum;
                ++r_idx;
            }
        }
    }

    for (int idx = 0; idx < nr; ++idx) {
        const double c = std::max(costs[static_cast<size_t>(idx)], 1e-6);
        const double sc = e_tot[static_cast<size_t>(idx)] / c;
        out_scores[static_cast<size_t>(idx)] = std::isfinite(sc) ? sc : 0.0;
    }
}

void SlidingKController::record_choice_locked(int k) noexcept {
    const int kc = std::clamp(k, 0, kMaxSpecK);
    last_choice_ = kc;
    k_hist_[static_cast<size_t>(kc)] += 1ULL;
    step_count_ += 1;
}

// ============================================================================
// Single-Slot & Unified-Batch K Selection (< 1 microsecond, zero heap alloc)
// ============================================================================

int SlidingKController::select_k(int slot, int active_batch_size) {
    std::lock_guard<std::mutex> lk(mu_);

    const int B = std::max(1, active_batch_size);
    const RungList& rl = rungs_for_batch_locked(B);
    if (rl.count <= 0) return 0;

    if (slot < 0 || slot >= static_cast<int>(slots_.size())) {
        const int fallback = cfg_.adaptive ? rl.vals[0] : snap_to_rungs_locked(rl, cfg_.fixed_k);
        record_choice_locked(fallback);
        return fallback;
    }

    SlotState& st = slots_[static_cast<size_t>(slot)];
    st.last_batch_size = B;

    if (st.force_k >= 0) {
        const int chosen = snap_to_rungs_locked(rl, st.force_k);
        st.last_k = chosen;
        record_choice_locked(chosen);
        return chosen;
    }

    if (!cfg_.adaptive || rl.count == 1) {
        const int chosen = (rl.count == 1) ? rl.vals[0] : snap_to_rungs_locked(rl, cfg_.fixed_k);
        st.last_k = chosen;
        record_choice_locked(chosen);
        return chosen;
    }

    const int ti = ctx_tier_of_tokens(st.num_computed_tokens);
    const bool is_prob = (st.temp_bucket > 0);
    st.last_all_greedy = !is_prob;
    const double ctx_scale = (st.num_computed_tokens > cfg_.ctx_threshold)
                                 ? (static_cast<double>(st.num_computed_tokens) / 1048576.0)
                                 : 0.0;

    std::array<double, kMaxRungs> scores{};
    batch_scores_locked(&slot, 1, B, rl, ti, is_prob, ctx_scale, scores);

    int best_idx = 0;
    int cur_idx = -1;
    for (int idx = 0; idx < rl.count; ++idx) {
        if (scores[static_cast<size_t>(idx)] > scores[static_cast<size_t>(best_idx)]) {
            best_idx = idx;
        }
        if (rl.vals[static_cast<size_t>(idx)] == st.last_k) {
            cur_idx = idx;
        }
    }

    int chosen = rl.vals[static_cast<size_t>(best_idx)];
    const bool early = (st.steps <= 3);
    const bool shifted = st.just_shifted;

    if (cur_idx >= 0 && best_idx != cur_idx) {
        const int cur_k = rl.vals[static_cast<size_t>(cur_idx)];
        double hyst = (chosen > cur_k) ? cfg_.hyst_up : cfg_.hyst_dn;
        if (shifted) {
            hyst = 0.002;
        } else if (early) {
            hyst = 0.008;
        }
        if (scores[static_cast<size_t>(best_idx)] <=
            scores[static_cast<size_t>(cur_idx)] * (1.0 + hyst)) {
            chosen = cur_k;
        } else if (!shifted && !early &&
                   (step_count_ - st.last_change_step < cfg_.cooldown_steps)) {
            chosen = cur_k;
        }
    }

    // Periodic lightweight recovery probe out of K=0 so hard-prose -> code transitions
    // never starve without draft observations! Keep st.last_k == 0 during a probe so
    // a failed probe returns immediately to K=0 on the next step without cooldown lag.
    bool is_zero_probe = false;
    if (chosen == 0 && cfg_.zero_probe_interval > 0) {
        const int k_probe = first_positive_rung_locked(rl);
        if (k_probe > 0 &&
            (st.probe_followup > 0 || st.zero_k_streak >= cfg_.zero_probe_interval)) {
            chosen = k_probe;
            is_zero_probe = true;
        }
    }

    if (!is_zero_probe) {
        if (chosen != st.last_k) {
            st.last_change_step = step_count_;
        }
        st.last_k = chosen;
    }
    record_choice_locked(chosen);
    return chosen;
}

int SlidingKController::select_batch_k(const int* active_slots, int num_reqs) {
    return select_batch_k(active_slots, num_reqs, -1, true);
}

int SlidingKController::select_batch_k(const int* active_slots,
                                       int num_reqs,
                                       int ctx_tier,
                                       bool all_greedy) {
    std::lock_guard<std::mutex> lk(mu_);

    if (!active_slots || num_reqs <= 0) {
        const RungList& rl = rungs_for_batch_locked(1);
        const int fallback = (rl.count > 0)
                                 ? (cfg_.adaptive ? rl.vals[0] : snap_to_rungs_locked(rl, cfg_.fixed_k))
                                 : 0;
        record_choice_locked(fallback);
        return fallback;
    }

    constexpr int kStackCap = 256;
    std::array<int, kStackCap> valid{};
    int n_valid = 0;
    const int n_slots_total = static_cast<int>(slots_.size());
    for (int i = 0; i < num_reqs && n_valid < kStackCap; ++i) {
        const int s = active_slots[i];
        if (s >= 0 && s < n_slots_total) {
            valid[static_cast<size_t>(n_valid++)] = s;
        }
    }

    if (n_valid == 0) {
        const RungList& rl = rungs_for_batch_locked(1);
        const int fallback = (rl.count > 0) ? rl.vals[0] : 0;
        record_choice_locked(fallback);
        return fallback;
    }

    const RungList& rl = rungs_for_batch_locked(n_valid);
    if (rl.count <= 0) {
        record_choice_locked(0);
        return 0;
    }

    int forced_k = -1;
    int32_t max_ctx = 0;
    int64_t sum_ctx = 0;
    bool inferred_greedy = all_greedy;
    bool any_shifted = false;
    bool any_early = false;
    bool want_zero_probe = false;

    for (int i = 0; i < n_valid; ++i) {
        SlotState& st = slots_[static_cast<size_t>(valid[static_cast<size_t>(i)])];
        st.last_batch_size = n_valid;
        if (st.force_k >= 0) {
            forced_k = (forced_k < 0) ? st.force_k : std::min(forced_k, st.force_k);
        }
        if (st.num_computed_tokens > max_ctx) max_ctx = st.num_computed_tokens;
        sum_ctx += st.num_computed_tokens;
        if (st.temp_bucket > 0) inferred_greedy = false;
        if (st.steps <= 3) any_early = true;
        else if (st.just_shifted) any_shifted = true;
        if (cfg_.zero_probe_interval > 0 &&
            (st.probe_followup > 0 || st.zero_k_streak >= cfg_.zero_probe_interval)) {
            want_zero_probe = true;
        }
    }

    for (int i = 0; i < n_valid; ++i) {
        slots_[static_cast<size_t>(valid[static_cast<size_t>(i)])].last_all_greedy = inferred_greedy;
    }

    if (forced_k >= 0) {
        const int chosen = snap_to_rungs_locked(rl, forced_k);
        last_batch_k_ = chosen;
        for (int i = 0; i < n_valid; ++i) {
            slots_[static_cast<size_t>(valid[static_cast<size_t>(i)])].last_k = chosen;
        }
        record_choice_locked(chosen);
        return chosen;
    }

    if (!cfg_.adaptive || rl.count == 1) {
        const int chosen = (rl.count == 1) ? rl.vals[0] : snap_to_rungs_locked(rl, cfg_.fixed_k);
        last_batch_k_ = chosen;
        for (int i = 0; i < n_valid; ++i) {
            slots_[static_cast<size_t>(valid[static_cast<size_t>(i)])].last_k = chosen;
        }
        record_choice_locked(chosen);
        return chosen;
    }

    const int ti = (ctx_tier >= 0) ? std::clamp(ctx_tier, 0, kNumCtxTiers - 1)
                                   : ctx_tier_of_tokens(max_ctx);
    const bool is_prob = !inferred_greedy;
    const double ctx_scale = (max_ctx > cfg_.ctx_threshold)
                                 ? (static_cast<double>(sum_ctx) / 1048576.0)
                                 : 0.0;

    std::array<double, kMaxRungs> scores{};
    batch_scores_locked(valid.data(), n_valid, n_valid, rl, ti, is_prob, ctx_scale, scores);

    int best_idx = 0;
    int cur_idx = -1;
    for (int idx = 0; idx < rl.count; ++idx) {
        if (scores[static_cast<size_t>(idx)] > scores[static_cast<size_t>(best_idx)]) {
            best_idx = idx;
        }
        if (rl.vals[static_cast<size_t>(idx)] == last_batch_k_) {
            cur_idx = idx;
        }
    }

    int chosen = rl.vals[static_cast<size_t>(best_idx)];
    if (cur_idx >= 0 && best_idx != cur_idx) {
        const int cur_k = rl.vals[static_cast<size_t>(cur_idx)];
        double hyst = (chosen > cur_k) ? cfg_.hyst_up : cfg_.hyst_dn;
        if (any_shifted) {
            hyst = 0.002;
        } else if (any_early) {
            hyst = 0.008;
        }
        if (scores[static_cast<size_t>(best_idx)] <=
            scores[static_cast<size_t>(cur_idx)] * (1.0 + hyst)) {
            chosen = cur_k;
        } else if (!any_shifted && !any_early &&
                   (step_count_ - last_batch_change_step_ < cfg_.cooldown_steps)) {
            chosen = cur_k;
        }
    }

    bool is_zero_probe = false;
    if (chosen == 0 && want_zero_probe) {
        const int k_probe = first_positive_rung_locked(rl);
        if (k_probe > 0) {
            chosen = k_probe;
            is_zero_probe = true;
        }
    }

    if (!is_zero_probe) {
        if (chosen != last_batch_k_) {
            last_batch_change_step_ = step_count_;
        }
        last_batch_k_ = chosen;
        for (int i = 0; i < n_valid; ++i) {
            slots_[static_cast<size_t>(valid[static_cast<size_t>(i)])].last_k = chosen;
        }
    }
    record_choice_locked(chosen);
    return chosen;
}

bool SlidingKController::should_break_burst(const int* active_slots,
                                            int num_reqs,
                                            int current_k,
                                            int ctx_tier,
                                            bool all_greedy) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!active_slots || num_reqs <= 0) return true;
    if (!cfg_.adaptive) return false;

    constexpr int kStackCap = 256;
    std::array<int, kStackCap> valid{};
    int n_valid = 0;
    const int n_slots_total = static_cast<int>(slots_.size());
    for (int i = 0; i < num_reqs && n_valid < kStackCap; ++i) {
        const int s = active_slots[i];
        if (s >= 0 && s < n_slots_total) {
            valid[static_cast<size_t>(n_valid++)] = s;
        }
    }
    if (n_valid == 0) return true;

    for (int i = 0; i < n_valid; ++i) {
        if (slots_[static_cast<size_t>(valid[static_cast<size_t>(i)])].force_k >= 0) {
            return false;
        }
    }

    const RungList& rl = rungs_for_batch_locked(n_valid);
    if (rl.count <= 1) return false;
    int cur_idx = -1;
    for (int idx = 0; idx < rl.count; ++idx) {
        if (rl.vals[static_cast<size_t>(idx)] == current_k) {
            cur_idx = idx;
            break;
        }
    }
    if (cur_idx < 0) return true;

    int32_t max_ctx = 0;
    int64_t sum_ctx = 0;
    bool inferred_greedy = all_greedy;
    bool any_shifted = false;
    bool early = false;
    int32_t min_steps = std::numeric_limits<int32_t>::max();

    for (int i = 0; i < n_valid; ++i) {
        const SlotState& st = slots_[static_cast<size_t>(valid[static_cast<size_t>(i)])];
        if (st.num_computed_tokens > max_ctx) max_ctx = st.num_computed_tokens;
        sum_ctx += st.num_computed_tokens;
        if (st.temp_bucket > 0) inferred_greedy = false;
        min_steps = std::min(min_steps, st.steps);
        if (st.steps <= 4) early = true;
        else if (st.just_shifted) any_shifted = true;
    }

    const int ti = (ctx_tier >= 0) ? std::clamp(ctx_tier, 0, kNumCtxTiers - 1)
                                   : ctx_tier_of_tokens(max_ctx);
    const double ctx_scale = (max_ctx > cfg_.ctx_threshold)
                                 ? (static_cast<double>(sum_ctx) / 1048576.0)
                                 : 0.0;

    std::array<double, kMaxRungs> scores{};
    batch_scores_locked(valid.data(), n_valid, n_valid, rl, ti, !inferred_greedy, ctx_scale, scores);

    int best_idx = 0;
    for (int idx = 1; idx < rl.count; ++idx) {
        if (scores[static_cast<size_t>(idx)] > scores[static_cast<size_t>(best_idx)]) {
            best_idx = idx;
        }
    }
    if (best_idx == cur_idx) return false;
    if (any_shifted) return true;

    const bool going_up = (rl.vals[static_cast<size_t>(best_idx)] > current_k);
    if (!going_up && inferred_greedy && current_k >= 5 && min_steps < 2) {
        return false;
    }
    const double margin = early
                              ? (going_up ? 0.045 : 0.020)
                              : (going_up ? cfg_.burst_break_up : cfg_.burst_break_dn);
    return scores[static_cast<size_t>(best_idx)] >
           scores[static_cast<size_t>(cur_idx)] * (1.0 + margin);
}

// ============================================================================
// Step Observation: Bayesian Hazard + Right-Censored Geometric SPRT/CUSUM + Cost
// ============================================================================

void SlidingKController::observe(int slot,
                                 int k_used,
                                 int accepted_draft_tokens,
                                 double step_ms) {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= static_cast<int>(slots_.size())) return;
    if (k_used < 0) return;

    SlotState& st = slots_[static_cast<size_t>(slot)];
    const int k = std::min(k_used, kMaxSpecK);

    // Feed live hardware step latency (handles K=0 AND K>0; ignores NaN/Inf/<=0)
    if (std::isfinite(step_ms) && step_ms > 0.05) {
        const int ti = ctx_tier_of_tokens(st.num_computed_tokens);
        const double ctx_scale = (st.num_computed_tokens > cfg_.ctx_threshold)
                                     ? (static_cast<double>(st.num_computed_tokens) / 1048576.0)
                                     : 0.0;
        observe_step_cost_locked(st.last_batch_size, k, step_ms, ti,
                                 st.last_all_greedy, ctx_scale);
    }

    // Vanilla decode (K == 0): advance zero_k_streak for periodic recovery probing
    if (k == 0) {
        st.just_shifted = false;
        st.zero_k_streak += 1;
        st.probe_followup = 0;
        observations_ += 1;
        return;
    }

    const int a = std::clamp(accepted_draft_tokens, 0, k);
    const bool full_hit = (a >= k);
    const double fail = full_hit ? 0.0 : 1.0;

    const bool was_probing =
        (cfg_.zero_probe_interval > 0) &&
        (st.zero_k_streak >= cfg_.zero_probe_interval || st.probe_followup > 0);

    st.just_shifted = false;

    // 1. Exact Right-Censored Geometric SPRT / Page-Hinkley CUSUM check
    if (cfg_.enable_cusum && st.steps >= 3) {
        const double p0 = base_p_locked(st);
        const double p_up = std::min(0.96, p0 + cfg_.cusum_delta);
        const double p_dn = std::max(0.12, p0 - cfg_.cusum_delta);
        if (p_up > p0 + 0.05) {
            double llr_up = 0.0;
            if (a > 0)      llr_up += static_cast<double>(a) * std::log(p_up / p0);
            if (!full_hit)  llr_up += std::log((1.0 - p_up) / (1.0 - p0));
            if (std::isfinite(llr_up)) {
                st.cusum_up = std::max(0.0, st.cusum_up + llr_up);
            }
        } else {
            st.cusum_up = 0.0;
        }
        if (p_dn < p0 - 0.05) {
            double llr_dn = 0.0;
            if (a > 0)      llr_dn += static_cast<double>(a) * std::log(p_dn / p0);
            if (!full_hit)  llr_dn += std::log((1.0 - p_dn) / (1.0 - p0));
            if (std::isfinite(llr_dn)) {
                st.cusum_dn = std::max(0.0, st.cusum_dn + llr_dn);
            }
        } else {
            st.cusum_dn = 0.0;
        }
    } else {
        st.cusum_up = 0.0;
        st.cusum_dn = 0.0;
    }

    // 2. Fast pooled survival update
    if (st.steps == 0) {
        st.s_fast = static_cast<double>(a);
        st.f_fast = fail;
    } else {
        st.s_fast = cfg_.lambda_fast * st.s_fast + static_cast<double>(a);
        st.f_fast = cfg_.lambda_fast * st.f_fast + fail;
    }

    // 3. Regime reset slow <- fast on CUSUM change-point
    const bool trig_up = cfg_.enable_cusum && (st.cusum_up >= cfg_.cusum_h_up);
    const bool trig_dn = cfg_.enable_cusum && (st.cusum_dn >= cfg_.cusum_h_dn);
    if (trig_up || trig_dn) {
        st.s_slow = st.s_fast;
        st.f_slow = st.f_fast;
        st.h_succ.fill(0.0);
        st.h_fail.fill(0.0);
        st.cusum_up = 0.0;
        st.cusum_dn = 0.0;
        st.just_shifted = true;
        if (trig_up) cusum_shifts_up_ += 1ULL;
        if (trig_dn) cusum_shifts_dn_ += 1ULL;
    } else {
        if (st.steps == 0) {
            st.s_slow = static_cast<double>(a);
            st.f_slow = fail;
        } else {
            st.s_slow = cfg_.lambda_slow * st.s_slow + static_cast<double>(a);
            st.f_slow = cfg_.lambda_slow * st.f_slow + fail;
        }
        const int tested_end = std::min(a + 1, k);
        const int max_k = cfg_.max_spec_k;
        const double l_slow = cfg_.lambda_slow;
        const double l_stale = cfg_.lambda_stale;
        for (int i = 1; i <= tested_end && i <= max_k; ++i) {
            st.h_succ[static_cast<size_t>(i)] *= l_slow;
            st.h_fail[static_cast<size_t>(i)] *= l_slow;
        }
        for (int i = tested_end + 1; i <= max_k; ++i) {
            st.h_succ[static_cast<size_t>(i)] *= l_stale;
            st.h_fail[static_cast<size_t>(i)] *= l_stale;
        }
    }

    // 4. Per-position right-censored hazard updates
    for (int i = 1; i <= a; ++i) {
        st.h_succ[static_cast<size_t>(i)] += 1.0;
    }
    if (a < k) {
        st.h_fail[static_cast<size_t>(a + 1)] += 1.0;
    }

    // Model-level empirical tail hazard beyond native draft horizon
    if (k > cfg_.native_horizon) {
        const int tested_tail_end = std::min(a + 1, k);
        for (int i = cfg_.native_horizon + 1; i <= tested_tail_end; ++i) {
            tail_succ_[static_cast<size_t>(i)] *= 0.995;
            tail_fail_[static_cast<size_t>(i)] *= 0.995;
            if (i <= a) {
                tail_succ_[static_cast<size_t>(i)] += 1.0;
            } else {
                tail_fail_[static_cast<size_t>(i)] += 1.0;
            }
        }
    }

    st.streak_full = full_hit ? (st.streak_full + 1) : 0;
    st.steps += 1;

    // 5. Update K=0 recovery probe state
    st.zero_k_streak = 0;
    if (was_probing) {
        if (st.just_shifted) {
            st.probe_followup = 0;
        } else if (full_hit) {
            st.probe_followup = 2; // keep probing until CUSUM snaps cleanly into code regime!
        } else if (a > 0) {
            st.probe_followup = std::max(0, st.probe_followup - 1);
        } else {
            st.probe_followup = 0; // miss on probe -> immediately drop back to K=0
        }
    } else {
        st.probe_followup = 0;
    }

    // 6. Update bounded temp-bucket prior using in-horizon survival only
    const int tbi = std::clamp(st.temp_bucket, 0, 2);
    const int k_in = std::min(k, cfg_.native_horizon);
    const int a_in = std::min(a, k_in);
    const double fail_in = (a_in >= k_in) ? 0.0 : 1.0;
    const double p_step = (static_cast<double>(a_in) + 0.5) /
                          (static_cast<double>(a_in) + fail_in + 1.0);
    const double lo = (tbi == 0) ? 0.65 : ((tbi == 1) ? 0.32 : 0.25);
    const double hi = (tbi == 0) ? 0.86 : ((tbi == 1) ? 0.68 : 0.60);
    temp_prior_p_[static_cast<size_t>(tbi)] =
        std::clamp(0.97 * temp_prior_p_[static_cast<size_t>(tbi)] + 0.03 * p_step, lo, hi);

    observations_ += 1;
}

// ============================================================================
// Introspection & Diagnostic Helpers
// ============================================================================

double SlidingKController::estimated_cost_ms(int batch_size,
                                             int k,
                                             int ctx_tier,
                                             bool all_greedy) const {
    std::lock_guard<std::mutex> lk(mu_);
    const RungList& rl = rungs_for_batch_locked(batch_size);
    std::array<double, kMaxRungs> costs{};
    compute_live_costs_locked(batch_size, ctx_tier, !all_greedy, 0.0, rl, costs);
    for (int i = 0; i < rl.count; ++i) {
        if (rl.vals[static_cast<size_t>(i)] == k) {
            return costs[static_cast<size_t>(i)];
        }
    }
    const int bb = batch_bucket_idx(batch_size);
    const int ti = std::clamp(ctx_tier, 0, kNumCtxTiers - 1);
    const CostBucketState& cb =
        cost_buckets_[static_cast<size_t>(cost_bucket_index(bb, ti, !all_greedy))];
    const double eff_scale = (cfg_.enable_online_cost && cb.scale_n > 0)
                                 ? cb.scale
                                 : ((cfg_.enable_online_cost && global_scale_n_ > 0)
                                        ? global_scale_ms_
                                        : 1.0);
    return std::max(0.05, eff_scale * prior_cost_rel_locked(bb, ti, !all_greedy, k));
}

void SlidingKController::get_live_costs(int batch_size,
                                        std::vector<int>& out_rungs,
                                        std::vector<double>& out_costs,
                                        int ctx_tier,
                                        bool all_greedy) const {
    std::lock_guard<std::mutex> lk(mu_);
    const RungList& rl = rungs_for_batch_locked(batch_size);
    std::array<double, kMaxRungs> costs{};
    compute_live_costs_locked(batch_size, ctx_tier, !all_greedy, 0.0, rl, costs);
    out_rungs.assign(rl.vals.begin(), rl.vals.begin() + rl.count);
    out_costs.assign(costs.begin(), costs.begin() + rl.count);
}

double SlidingKController::estimated_accept_prob(int slot) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= static_cast<int>(slots_.size())) {
        return temp_prior_p_[0];
    }
    return base_p_locked(slots_[static_cast<size_t>(slot)]);
}

SlidingKStats SlidingKController::get_stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    SlidingKStats s;
    s.step_count = step_count_;
    s.observations = observations_;
    s.last_choice = last_choice_;
    s.cusum_shifts_up = cusum_shifts_up_;
    s.cusum_shifts_dn = cusum_shifts_dn_;
    s.cost_observations = cost_observations_;
    s.k_hist = k_hist_;
    return s;
}

} // namespace sybila
