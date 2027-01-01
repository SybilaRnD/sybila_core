#include "sybila/metrics.hpp"
#include "sybila/ngram_spec.hpp"
#include "sybila/sliding_k.hpp"
#include "sybila/types.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (cond) {                                                                \
            ++g_pass;                                                              \
        } else {                                                                   \
            ++g_fail;                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        }                                                                          \
    } while (0)

// ============================================================================
// 1. Sliding-K v21 Controller Tests
// ============================================================================

void test_sliding_k_family_presets_and_custom_rungs() {
    using namespace sybila;

    {
        auto cfg = SlidingKConfig::for_family(ModelFamily::kDsv41);
        SlidingKController ctrl(cfg);
        const auto& allowed = ctrl.config().allowed_k;
        const std::vector<int> expected = {0, 2, 3, 5, 7};
        CHECK(allowed == expected, "DSV4.1 default ladder is {0,2,3,5,7}");
    }
    {
        auto cfg = SlidingKConfig::for_family(ModelFamily::kQwen4);
        SlidingKController ctrl(cfg);
        const auto& allowed = ctrl.config().allowed_k;
        const std::vector<int> expected = {0, 1, 2, 3};
        CHECK(allowed == expected, "Qwen4 default MTP ladder is {0,1,2,3}");
    }
    {
        auto cfg = SlidingKConfig::for_family(ModelFamily::kNemoChonk);
        SlidingKController ctrl(cfg);
        const auto& allowed = ctrl.config().allowed_k;
        const std::vector<int> expected = {0, 1, 2, 3};
        CHECK(allowed == expected, "NemoChonk default MTP ladder is {0,1,2,3}");
    }
    {
        // Unsorted / duplicate / out-of-range allowed_k sanitization
        SlidingKConfig cfg;
        cfg.max_spec_k = kMaxSpecK;
        cfg.allowed_k = {10, 5, -2, 0, 5, 99, 2, 8};
        SlidingKController ctrl(cfg);
        const std::vector<int> expected = {0, 2, 5, 8, 10};
        CHECK(ctrl.config().allowed_k == expected, "Custom allowed_k sorted, deduped, clamped");
    }
    {
        // Fixed mode & per-slot force_k override
        auto cfg = SlidingKConfig::for_family(ModelFamily::kDsv41);
        cfg.adaptive = false;
        cfg.fixed_k = 5;
        SlidingKController ctrl(cfg);
        CHECK(ctrl.select_k(0, 1) == 5, "Fixed mode snaps to configured fixed_k=5");

        cfg.adaptive = true;
        ctrl.init(cfg);
        ctrl.set_slot_context(0, 0.0f, 100, 3);
        CHECK(ctrl.select_k(0, 1) == 3, "Per-slot force_k=3 overrides adaptive selection");
        ctrl.reset_slot(0);
        CHECK(ctrl.select_k(0, 1) != 0, "reset_slot clears force_k and returns greedy adaptive K");
    }
}

void test_sliding_k_code_prose_code_adaptation_dsv41() {
    using namespace sybila;

    auto cfg = SlidingKConfig::for_family(ModelFamily::kDsv41);
    SlidingKController ctrl(cfg);

    // Phase 1: High-accept code (100% acceptance) -> should settle at K = 7
    int k_code1 = 0;
    for (int step = 0; step < 25; ++step) {
        k_code1 = ctrl.select_k(0, 1);
        const double ms = 6.65 + 0.50 * static_cast<double>(k_code1);
        ctrl.observe(0, k_code1, k_code1, ms);
    }
    CHECK(k_code1 == 7, "DSV4.1 Phase 1 (high-accept code) converges to K=7");

    // Phase 2: Sharp transition to hard low-accept prose (0 accepted drafts) -> drops to K=0
    int k_prose_min = 99;
    int zero_count = 0;
    for (int step = 0; step < 30; ++step) {
        const int k = ctrl.select_k(0, 1);
        if (k < k_prose_min) k_prose_min = k;
        if (k == 0) ++zero_count;
        const double ms = (k == 0) ? 6.65 : (7.35 + 0.40 * static_cast<double>(k));
        ctrl.observe(0, k, 0, ms);
    }
    const auto stats_mid = ctrl.get_stats();
    CHECK(k_prose_min == 0, "DSV4.1 Phase 2 (hard prose) drops down to K=0");
    CHECK(zero_count >= 15, "DSV4.1 Phase 2 spends majority of hard prose steps at K=0");
    CHECK(stats_mid.cusum_shifts_dn >= 1, "DSV4.1 CUSUM detected downward regime shift");

    // Phase 3: Transition BACK to high-accept code -> probes out of K=0 and snaps back to K=7!
    int k_code2 = 0;
    for (int step = 0; step < 35; ++step) {
        k_code2 = ctrl.select_k(0, 1);
        const double ms = (k_code2 == 0) ? 6.65 : (7.35 + 0.40 * static_cast<double>(k_code2));
        ctrl.observe(0, k_code2, k_code2, ms);
    }
    const auto stats_end = ctrl.get_stats();
    CHECK(k_code2 == 7, "DSV4.1 Phase 3 (back to code) recovers cleanly to K=7");
    CHECK(stats_end.cusum_shifts_up >= 1, "DSV4.1 CUSUM detected upward regime shift");
}

void test_sliding_k_code_prose_code_adaptation_mtp() {
    using namespace sybila;

    for (ModelFamily fam : {ModelFamily::kQwen4, ModelFamily::kNemoChonk}) {
        auto cfg = SlidingKConfig::for_family(fam);
        SlidingKController ctrl(cfg);

        // Phase 1: High-accept code -> K = 3
        int k_code1 = 0;
        for (int step = 0; step < 20; ++step) {
            k_code1 = ctrl.select_k(0, 1);
            ctrl.observe(0, k_code1, k_code1, 5.0 + 0.7 * static_cast<double>(k_code1));
        }
        CHECK(k_code1 == 3, "MTP family Phase 1 (code) converges to K=3");

        // Phase 2: Low-accept prose (0 accepted) -> K = 0
        int zero_hits = 0;
        for (int step = 0; step < 30; ++step) {
            const int k = ctrl.select_k(0, 1);
            if (k == 0) ++zero_hits;
            ctrl.observe(0, k, 0, 5.0 + 0.7 * static_cast<double>(k));
        }
        CHECK(zero_hits >= 15, "MTP family Phase 2 (hard prose) adapts down to K=0");

        // Phase 3: Back to high-accept code -> recovers to K = 3
        int k_code2 = 0;
        for (int step = 0; step < 35; ++step) {
            k_code2 = ctrl.select_k(0, 1);
            ctrl.observe(0, k_code2, k_code2, 5.0 + 0.7 * static_cast<double>(k_code2));
        }
        CHECK(k_code2 == 3, "MTP family Phase 3 (back to code) recovers to K=3");
    }
}

void test_sliding_k_slot_isolation_and_batch_selection() {
    using namespace sybila;

    auto cfg = SlidingKConfig::for_family(ModelFamily::kDsv41);
    SlidingKController ctrl(cfg);

    // Train slot 0 on high-accept code, slot 1 on hard prose, slot 2 on medium prose
    for (int step = 0; step < 25; ++step) {
        const int k0 = ctrl.select_k(0, 1);
        ctrl.observe(0, k0, k0, 9.5);

        const int k1 = ctrl.select_k(1, 1);
        ctrl.observe(1, k1, 0, 7.0);

        const int k2 = ctrl.select_k(2, 1);
        const int acc2 = (k2 > 0) ? ((step % 2 == 0) ? 1 : 0) : 0;
        ctrl.observe(2, k2, acc2, 8.2);
    }

    const int solo0 = ctrl.select_k(0, 1);
    const int solo1 = ctrl.select_k(1, 1);
    CHECK(solo0 == 7, "Slot 0 (code) stays at K=7 isolated from Slot 1 prose");
    CHECK(solo1 == 0 || solo1 == 2, "Slot 1 (prose) stays at low K isolated from Slot 0 code");
    CHECK(ctrl.estimated_accept_prob(0) > 0.85, "Slot 0 estimated p > 0.85");
    CHECK(ctrl.estimated_accept_prob(1) < 0.35, "Slot 1 estimated p < 0.35");

    // Batch selection across active slots {0, 1} for unified HIPGraph
    const int pair_slots[2] = {0, 1};
    const int k_pair = ctrl.select_batch_k(pair_slots, 2);
    bool valid_rung = false;
    for (int r : ctrl.config().allowed_k) {
        if (r == k_pair) valid_rung = true;
    }
    CHECK(valid_rung, "select_batch_k returns a valid rung from allowed_k");

    // Homogeneous high-accept batch {0, 3, 4} should pick high K
    for (int s : {3, 4}) {
        for (int step = 0; step < 15; ++step) {
            const int ks = ctrl.select_k(s, 3);
            ctrl.observe(s, ks, ks, 13.0);
        }
    }
    const int code_batch[3] = {0, 3, 4};
    int k_code_batch = 0;
    for (int i = 0; i < 6; ++i) {
        k_code_batch = ctrl.select_batch_k(code_batch, 3);
    }
    CHECK(k_code_batch >= 5, "Homogeneous code batch selects high common K (>=5)");

    // Resetting slot 1 restores fresh prior without touching slot 0
    ctrl.reset_slot(1);
    CHECK(ctrl.estimated_accept_prob(1) >= 0.65, "reset_slot restores slot 1 to fresh prior");
    CHECK(ctrl.estimated_accept_prob(0) > 0.85, "reset_slot(1) leaves slot 0 intact");

    // Burst early-exit hook: steady at optimal K -> false; sudden shift -> true
    CHECK(!ctrl.should_break_burst(code_batch, 3, k_code_batch),
          "should_break_burst is false when already at optimal K");
    for (int step = 0; step < 5; ++step) {
        for (int s : code_batch) ctrl.observe(s, 7, 0, 18.0);
    }
    CHECK(ctrl.should_break_burst(code_batch, 3, 7),
          "should_break_burst triggers true after sharp regime shift");
}

void test_sliding_k_pava_monotonicity_and_online_calibration() {
    using namespace sybila;

    auto cfg = SlidingKConfig::for_family(ModelFamily::kDsv41);
    cfg.min_marginal_ms_per_k = 0.15;
    SlidingKController ctrl(cfg);

    // Feed strongly INVERTED (non-monotonic) measured step_ms across rungs!
    for (int iter = 0; iter < 20; ++iter) {
        ctrl.observe_step_cost(1, 0, 10.5, 0, true);
        ctrl.observe_step_cost(1, 2, 11.2, 0, true);
        ctrl.observe_step_cost(1, 3, 9.0, 0, true);
        ctrl.observe_step_cost(1, 5, 7.2, 0, true);
        ctrl.observe_step_cost(1, 7, 7.5, 0, true);
    }

    std::vector<int> rungs;
    std::vector<double> costs;
    ctrl.get_live_costs(1, rungs, costs, 0, true);
    CHECK(rungs.size() == 5 && costs.size() == 5, "get_live_costs returns all 5 DSV4.1 rungs");

    bool pava_monotone = true;
    for (size_t i = 0; i + 1 < rungs.size(); ++i) {
        const double min_gap = cfg.min_marginal_ms_per_k *
                               static_cast<double>(rungs[i + 1] - rungs[i]);
        if (costs[i + 1] + 1e-9 < costs[i] + min_gap) {
            pava_monotone = false;
            std::fprintf(stderr, "PAVA violation: k=%d (%.4f) -> k=%d (%.4f), min_gap=%.4f\n",
                         rungs[i], costs[i], rungs[i + 1], costs[i + 1], min_gap);
        }
    }
    CHECK(pava_monotone, "PAVA guarantees strict isotonic monotonicity under inverted step_ms");

    // Verify global affine scale propagation on uniform 2x speedup after initial anchor
    SlidingKController ctrl_fast(SlidingKConfig::for_spec_mode(SpecMode::kDspark, 7));
    // Anchor at ~10 ms baseline first, then simulate a 2x faster kernel deployment
    for (int iter = 0; iter < 6; ++iter) {
        ctrl_fast.observe_step_cost(1, 2, 10.0, 0, true);
    }
    const double base_k7 = ctrl_fast.estimated_cost_ms(1, 7);
    for (int iter = 0; iter < 15; ++iter) {
        ctrl_fast.observe_step_cost(1, 2, 5.0, 0, true);
    }
    const double scaled_k7 = ctrl_fast.estimated_cost_ms(1, 7);
    CHECK(scaled_k7 < base_k7 * 0.75,
          "Affine scale propagates observed speedup on K=2 to unvisited rung K=7");

    // Verify Winsorization absorbs a single 500ms glitch spike
    const double pre_spike = ctrl_fast.estimated_cost_ms(1, 2);
    ctrl_fast.observe_step_cost(1, 2, 500.0, 0, true);
    const double post_spike = ctrl_fast.estimated_cost_ms(1, 2);
    CHECK(post_spike < pre_spike * 1.25, "Winsorization prevents single 500ms spike from poisoning cost");
}

void test_sliding_k_hardware_agnostic_cold_start_2ms_vs_40ms() {
    using namespace sybila;

    // Identical model- & hardware-agnostic config (no per-GPU / per-model ms tables!)
    const auto cfg = SlidingKConfig::for_spec_mode(SpecMode::kDspark, 7);

    // Cold-start dimensionless prior must be anchored at 1.0 for (B=1, K=0)
    {
        SlidingKController cold(cfg);
        CHECK(std::fabs(cold.estimated_cost_ms(1, 0) - 1.0) < 1e-6,
              "Cold-start dimensionless prior is anchored at 1.0 for (B=1, K=0)");
    }

    // Test across two wildly different synthetic GPU speeds: fast 2.0ms GPU vs slow 40.0ms GPU
    for (double base_ms : {2.0, 40.0}) {
        SlidingKController ctrl(cfg);

        // Synthetic silicon cost curve: C(K) = base_ms * (1.0 + 0.10*(K>0) + 0.08*K)
        auto synth_ms = [&](int k) {
            return base_ms * (1.0 + (k > 0 ? 0.10 : 0.0) + 0.08 * static_cast<double>(k));
        };

        // Very first observation at K=7 immediately anchors physical scale!
        ctrl.observe_step_cost(1, 7, synth_ms(7), 0, true);
        const double est_k7_step1 = ctrl.estimated_cost_ms(1, 7);
        const double est_k0_step1 = ctrl.estimated_cost_ms(1, 0);
        CHECK(std::fabs(est_k7_step1 - synth_ms(7)) < synth_ms(7) * 0.15,
              "Step-1 cold-start immediately anchors observed rung to true GPU ms (2ms/40ms)");
        CHECK(std::fabs(est_k0_step1 - synth_ms(0)) < synth_ms(0) * 0.25,
              "Step-1 cold-start propagates physical scale to unvisited K=0 (2ms/40ms)");

        // Unvisited batch bucket (B=4) also inherits discovered GPU speed via global_scale_ms_
        const double est_b4_k0 = ctrl.estimated_cost_ms(4, 0);
        CHECK(est_b4_k0 > base_ms * 0.9 && est_b4_k0 < base_ms * 2.5,
              "Unvisited batch bucket inherits physical silicon scale automatically");

        // Fast cold-start convergence within 4 observations per rung
        for (int iter = 0; iter < 4; ++iter) {
            for (int k : {0, 2, 3, 5, 7}) {
                ctrl.observe_step_cost(1, k, synth_ms(k), 0, true);
            }
        }
        std::vector<int> rungs;
        std::vector<double> costs;
        ctrl.get_live_costs(1, rungs, costs, 0, true);
        bool accurate = true;
        bool monotone = true;
        for (size_t i = 0; i < rungs.size(); ++i) {
            const double truth = synth_ms(rungs[i]);
            if (std::fabs(costs[i] - truth) > truth * 0.08) accurate = false;
            if (i + 1 < rungs.size() && costs[i + 1] <= costs[i]) monotone = false;
        }
        CHECK(accurate, "Within 4 obs/rung, live cost curve converges within 8% on both 2ms and 40ms GPUs");
        CHECK(monotone, "Auto-calibrated live cost curve is strictly monotonic on both 2ms and 40ms GPUs");

        // Full code -> prose -> code adaptation works identically on both 2ms and 40ms GPUs!
        int k_code1 = 0;
        for (int s = 0; s < 20; ++s) {
            k_code1 = ctrl.select_k(0, 1);
            ctrl.observe(0, k_code1, k_code1, synth_ms(k_code1));
        }
        CHECK(k_code1 == 7, "High-accept code converges to K=7 on both 2ms and 40ms GPUs");

        int zeros = 0;
        for (int s = 0; s < 30; ++s) {
            const int k = ctrl.select_k(0, 1);
            if (k == 0) ++zeros;
            ctrl.observe(0, k, 0, synth_ms(k));
        }
        CHECK(zeros >= 15, "Low-accept prose drops to K=0 identically on both 2ms and 40ms GPUs");

        int k_code2 = 0;
        for (int s = 0; s < 35; ++s) {
            k_code2 = ctrl.select_k(0, 1);
            ctrl.observe(0, k_code2, k_code2, synth_ms(k_code2));
        }
        CHECK(k_code2 == 7, "Back-to-code recovers to K=7 identically on both 2ms and 40ms GPUs");
    }
}

void test_sliding_k_nan_inf_safety_and_latency() {
    using namespace sybila;

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -std::numeric_limits<double>::infinity();

    // Poisoned config sanitization
    SlidingKConfig bad;
    bad.max_slots = 4;
    bad.lambda_slow = qnan;
    bad.lambda_fast = pinf;
    bad.p_min = 0.9;
    bad.p_max = 0.1; // inverted!
    bad.cusum_delta = ninf;
    bad.min_marginal_ms_per_k = qnan;
    bad.custom_cost_b1_ms[2] = qnan;
    SlidingKController ctrl(bad);

    ctrl.set_slot_context(0, std::numeric_limits<float>::quiet_NaN(), -50, -1);
    ctrl.observe(0, 2, 1, qnan);
    ctrl.observe(0, 2, 1, pinf);
    ctrl.observe(0, 2, 1, ninf);
    ctrl.observe(0, 2, 1, -10.0);
    ctrl.observe(0, 2, 999, 8.0);
    ctrl.observe(0, 2, -5, 8.0);
    ctrl.observe(-1, 2, 1, 8.0);
    ctrl.observe(999, 2, 1, 8.0);

    const int k0 = ctrl.select_k(0, 1);
    const int k_oob = ctrl.select_k(-5, 0);
    const int k_null = ctrl.select_batch_k(nullptr, 0);
    CHECK(k0 >= 0 && k0 <= kMaxSpecK, "select_k valid after NaN/Inf/OOB inputs");
    CHECK(k_oob >= 0 && k_oob <= kMaxSpecK, "select_k OOB slot returns safe rung");
    CHECK(k_null >= 0 && k_null <= kMaxSpecK, "select_batch_k nullptr returns safe rung");
    CHECK(std::isfinite(ctrl.estimated_cost_ms(1, 2)), "estimated_cost_ms remains finite");
    CHECK(std::isfinite(ctrl.estimated_accept_prob(0)), "estimated_accept_prob remains finite");

    // Performance check: < 1 microsecond per decision
    SlidingKController perf_ctrl(SlidingKConfig::for_family(ModelFamily::kDsv41));
    for (int i = 0; i < 8; ++i) {
        perf_ctrl.observe(i, 5, 4, 9.3);
    }
    constexpr int kIters = 100000;
    volatile int sink = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        sink += perf_ctrl.select_k(i & 7, 4);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ns_per_select =
        std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kIters);
    (void)sink;
    std::printf("[PERF] SlidingKController::select_k avg = %.1f ns/decision\n", ns_per_select);
    CHECK(ns_per_select < 1000.0, "SlidingKController::select_k runs in < 1 microsecond");
}

// ============================================================================
// 2. N-gram Prompt Lookup Speculative Drafter Tests
// ============================================================================

void test_ngram_code_diff_and_json_lookup() {
    using namespace sybila;

    NgramSpecConfig cfg;
    cfg.n_max = 5;
    cfg.n_min = 3;
    cfg.max_draft_k = 5;
    NgramSpecDrafter drafter(cfg);

    // Code diff scenario: prompt has original function, generation starts rewriting it
    std::vector<int32_t> prompt;
    // Preamble noise
    for (int32_t t = 100; t < 130; ++t) prompt.push_back(t);
    // Function body: [501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512]
    const std::vector<int32_t> fn_body = {
        501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512
    };
    prompt.insert(prompt.end(), fn_body.begin(), fn_body.end());
    // Diff separator
    for (int32_t t = 200; t < 215; ++t) prompt.push_back(t);
    // Generation begins matching first 5 tokens of fn_body
    prompt.insert(prompt.end(), fn_body.begin(), fn_body.begin() + 5);

    drafter.ingest_prompt(0, prompt.data(), static_cast<int>(prompt.size()));

    int32_t draft[5] = {};
    const int n1 = drafter.propose_draft(0, 5, draft);
    CHECK(n1 == 5, "Code diff 5-gram hit drafts full 5 tokens");
    CHECK(draft[0] == 506 && draft[1] == 507 && draft[2] == 508 &&
          draft[3] == 509 && draft[4] == 510,
          "Code diff drafted exact continuation tokens [506..510]");

    // Accept those 5 tokens and propose next step
    drafter.append_tokens(0, draft, n1);
    int32_t draft2[5] = {};
    const int n2 = drafter.propose_draft(0, 5, draft2);
    CHECK(n2 == 5, "Second step continues drafting seamlessly");
    CHECK(draft2[0] == 511 && draft2[1] == 512 && draft2[2] == 200,
          "Second step drafts exact tail [511, 512, 200, ...]");

    // Structured JSON template scenario on slot 1
    // Tokens representing: {"id": 1, "name": "alpha", "role": "dev"} {"id": 2, "name":
    const std::vector<int32_t> json_prompt = {
        10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
        10, 11, 12, 99, 14, 15, 16
    };
    drafter.ingest_prompt(1, json_prompt.data(), static_cast<int>(json_prompt.size()));
    int32_t jdraft[4] = {};
    const int jn = drafter.propose_draft(1, 4, jdraft);
    CHECK(jn == 4, "JSON repeated key 3-gram drafts 4 tokens");
    CHECK(jdraft[0] == 17 && jdraft[1] == 18 && jdraft[2] == 19 && jdraft[3] == 20,
          "JSON draft matches exact following key tokens");
}

void test_ngram_non_matching_recent_and_longest_preference() {
    using namespace sybila;

    NgramSpecDrafter drafter;

    // 1. Non-matching unique prose returns 0
    std::vector<int32_t> unique_prose(200);
    for (int i = 0; i < 200; ++i) unique_prose[static_cast<size_t>(i)] = 10000 + i;
    drafter.ingest_prompt(0, unique_prose.data(), static_cast<int>(unique_prose.size()));
    int32_t out[5] = {-1, -1, -1, -1, -1};
    CHECK(drafter.propose_draft(0, 5, out) == 0, "Non-matching unique prose returns 0 drafts");

    // 2. Most-recent match preference (same n=3 occurs twice, must pick the newer occurrence!)
    const std::vector<int32_t> recent_seq = {
        10, 20, 30, 111, 112, 113, 114, 115, // older match
        900, 901, 902,
        10, 20, 30, 222, 223, 224, 225, 226, // newer match!
        950, 951, 952,
        10, 20, 30                           // current suffix
    };
    drafter.ingest_prompt(1, recent_seq.data(), static_cast<int>(recent_seq.size()));
    const int nr = drafter.propose_draft(1, 5, out);
    CHECK(nr == 5, "Most-recent preference returns 5 tokens");
    CHECK(out[0] == 222 && out[1] == 223 && out[2] == 224 && out[3] == 225 && out[4] == 226,
          "Prefers most recent match [222..226] over stale [111..115]");

    // 3. Longest-match preference (earlier n=5 beats more recent n=3!)
    const std::vector<int32_t> longest_seq = {
        1, 2, 3, 4, 5, 555, 556, 557, 558, 559, // earlier 5-gram match!
        800, 801,
        99, 98, 3, 4, 5, 333, 334, 335, 336,    // more recent 3-gram match
        850, 851,
        1, 2, 3, 4, 5                           // current suffix
    };
    drafter.ingest_prompt(2, longest_seq.data(), static_cast<int>(longest_seq.size()));
    const int nl = drafter.propose_draft(2, 5, out);
    CHECK(nl == 5, "Longest-match preference returns 5 tokens");
    CHECK(out[0] == 555 && out[1] == 556 && out[2] == 557 && out[3] == 558 && out[4] == 559,
          "Prefers longest matching 5-gram [555..559] over shorter recent 3-gram [333..336]");
}

void test_ngram_self_overlap_wraparound_and_safety() {
    using namespace sybila;

    NgramSpecConfig cfg;
    cfg.max_slots = 4;
    cfg.n_max = 5;
    cfg.n_min = 3;
    cfg.max_draft_k = 5;
    cfg.max_window_tokens = 256; // small window to exercise ring wrap-around thoroughly!
    NgramSpecDrafter drafter(cfg);

    // 1. Degenerate identical repetition [7,7,7,7,7,7,7,7]: must NOT infinite-loop or exceed avail=1
    const std::vector<int32_t> ones(8, 7);
    drafter.ingest_prompt(0, ones.data(), static_cast<int>(ones.size()));
    int32_t out[8] = {};
    const int n_rep = drafter.propose_draft(0, 5, out);
    CHECK(n_rep == 1 && out[0] == 7, "Self-overlapping constant sequence safely caps draft to avail=1");

    // 2. Periodic cycle [1,2,3,1,2,3]: avail = last_pos - cand = 3 (< k_wanted=5)
    const std::vector<int32_t> cyc = {1, 2, 3, 1, 2, 3};
    drafter.ingest_prompt(0, cyc.data(), static_cast<int>(cyc.size()));
    const int n_cyc = drafter.propose_draft(0, 5, out);
    CHECK(n_cyc == 3 && out[0] == 1 && out[1] == 2 && out[2] == 3,
          "Periodic cycle caps draft at avail=3 with no OOB or infinite loop");

    // 3. Ring wrap-around eviction test (window=256, push 600 tokens)
    std::vector<int32_t> long_seq;
    long_seq.reserve(600);
    // Early pattern at [0..7] (will be evicted once >256 tokens pushed!)
    const int32_t evicted_pat[8] = {42, 43, 44, 45, 46, 777, 778, 779};
    for (int32_t t : evicted_pat) long_seq.push_back(t);
    for (int i = 0; i < 400; ++i) long_seq.push_back(20000 + i);
    // Recent live pattern near end of window
    const int32_t live_pat[8] = {81, 82, 83, 84, 85, 888, 889, 890};
    for (int32_t t : live_pat) long_seq.push_back(t);
    for (int i = 0; i < 50; ++i) long_seq.push_back(30000 + i);

    // Append evicted prefix -> must NOT match (evicted from 256-token ring!)
    for (int i = 0; i < 5; ++i) long_seq.push_back(evicted_pat[i]);
    drafter.ingest_prompt(1, long_seq.data(), static_cast<int>(long_seq.size()));
    CHECK(drafter.slot_token_count(1) == 256, "Bounded ring retains exact max_window_tokens=256");
    CHECK(drafter.propose_draft(1, 5, out) == 0,
          "Evicted n-gram outside rolling window returns 0 cleanly");

    // Now append live pattern prefix -> MUST match live [888, 889, 890]!
    drafter.append_tokens(1, live_pat, 5);
    const int n_live = drafter.propose_draft(1, 3, out);
    CHECK(n_live == 3 && out[0] == 888 && out[1] == 889 && out[2] == 890,
          "Live n-gram inside wrapped ring buffer matches accurately");

    // 4. Slot isolation, reset_slot, and OOB guards
    drafter.ingest_prompt(2, cyc.data(), static_cast<int>(cyc.size()));
    drafter.reset_slot(1);
    CHECK(drafter.slot_token_count(1) == 0, "reset_slot(1) empties slot 1");
    CHECK(drafter.propose_draft(1, 3, out) == 0, "reset_slot(1) clears prior matches");
    CHECK(drafter.propose_draft(2, 3, out) == 3, "reset_slot(1) does not disturb slot 2");

    CHECK(drafter.propose_draft(-1, 3, out) == 0, "Negative slot returns 0 safely");
    CHECK(drafter.propose_draft(99, 3, out) == 0, "Out-of-range slot returns 0 safely");
    CHECK(drafter.propose_draft(2, 0, out) == 0, "k_wanted=0 returns 0 safely");
    CHECK(drafter.propose_draft(2, 3, nullptr) == 0, "nullptr output returns 0 safely");
    CHECK(drafter.propose_draft(2, 100, out) <= cfg.max_draft_k, "k_wanted capped to max_draft_k");
}

// ============================================================================
// 3. Prometheus MetricsRegistry Tests
// ============================================================================

struct ParsedHistCheck {
    std::vector<std::pair<std::string, uint64_t>> buckets;
    bool     has_help  = false;
    bool     has_type  = false;
    bool     has_sum   = false;
    bool     has_count = false;
    double   sum       = 0.0;
    uint64_t count     = 0;
};

ParsedHistCheck parse_prom_histogram(const std::string& text, const std::string& metric_name) {
    ParsedHistCheck res;
    std::istringstream iss(text);
    std::string line;
    const std::string help_pfx   = "# HELP " + metric_name + " ";
    const std::string type_line  = "# TYPE " + metric_name + " histogram";
    const std::string bucket_pfx = metric_name + "_bucket{";
    const std::string sum_pfx    = metric_name + "_sum{";
    const std::string count_pfx  = metric_name + "_count{";

    while (std::getline(iss, line)) {
        if (line.rfind(help_pfx, 0) == 0) {
            res.has_help = true;
        } else if (line == type_line) {
            res.has_type = true;
        } else if (line.rfind(bucket_pfx, 0) == 0) {
            const size_t le_pos = line.find("le=\"");
            const size_t le_end = (le_pos != std::string::npos) ? line.find('"', le_pos + 4) : std::string::npos;
            const size_t sp_pos = line.rfind(' ');
            if (le_pos != std::string::npos && le_end != std::string::npos && sp_pos != std::string::npos) {
                const std::string le_val = line.substr(le_pos + 4, le_end - (le_pos + 4));
                const uint64_t val = std::strtoull(line.c_str() + sp_pos + 1, nullptr, 10);
                res.buckets.emplace_back(le_val, val);
            }
        } else if (line.rfind(sum_pfx, 0) == 0) {
            const size_t sp_pos = line.rfind(' ');
            if (sp_pos != std::string::npos) {
                res.has_sum = true;
                res.sum = std::strtod(line.c_str() + sp_pos + 1, nullptr);
            }
        } else if (line.rfind(count_pfx, 0) == 0) {
            const size_t sp_pos = line.rfind(' ');
            if (sp_pos != std::string::npos) {
                res.has_count = true;
                res.count = std::strtoull(line.c_str() + sp_pos + 1, nullptr, 10);
            }
        }
    }
    return res;
}

void verify_histogram_valid(const std::string& prom,
                            const std::string& metric_name,
                            size_t expected_total_buckets,
                            uint64_t expected_count,
                            double expected_sum) {
    const auto h = parse_prom_histogram(prom, metric_name);
    CHECK(h.has_help && h.has_type, (metric_name + " has # HELP and # TYPE histogram").c_str());
    CHECK(h.has_sum && h.has_count, (metric_name + " has _sum and _count").c_str());
    CHECK(h.buckets.size() == expected_total_buckets,
          (metric_name + " has expected bucket count").c_str());
    CHECK(h.count == expected_count, (metric_name + " _count matches expected").c_str());
    CHECK(std::fabs(h.sum - expected_sum) < 1e-6, (metric_name + " _sum matches expected").c_str());

    bool monotone = true;
    for (size_t i = 0; i + 1 < h.buckets.size(); ++i) {
        if (h.buckets[i].second > h.buckets[i + 1].second) {
            monotone = false;
        }
    }
    CHECK(monotone, (metric_name + " bucket counts are monotonically non-decreasing").c_str());
    if (!h.buckets.empty()) {
        CHECK(h.buckets.back().first == "+Inf" && h.buckets.back().second == h.count,
              (metric_name + " +Inf bucket equals _count").c_str());
    }
}

void test_metrics_histograms_counters_and_escaping() {
    using namespace sybila;

    MetricsRegistry reg;
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();

    // Populate all 4 histograms (including boundary values, overflow, negative clamped, NaN/Inf ignored)
    reg.observe_ttft(0.004);
    reg.observe_ttft(0.05);
    reg.observe_ttft(2.0);
    reg.observe_ttft(45.0); // > 30s -> +Inf bin
    reg.observe_ttft(-1.0); // clamped to 0.0 -> first bin
    reg.observe_ttft(qnan); // ignored
    reg.observe_ttft(pinf); // ignored

    reg.observe_tpot(0.001);
    reg.observe_tpot(0.012);
    reg.observe_tpot(0.9); // > 0.5s -> +Inf bin

    reg.observe_e2e(0.05);
    reg.observe_e2e(12.5);
    reg.observe_e2e(400.0); // > 300s -> +Inf bin

    reg.observe_queue_wait(0.0005);
    reg.observe_queue_wait(0.25);
    reg.observe_queue_wait(120.0); // > 60s -> +Inf bin

    // Populate counters
    reg.inc_request_started(128);
    reg.inc_request_started(256);
    reg.inc_request_finished(FinishReason::kStop, 64);
    reg.inc_request_finished(FinishReason::kLength, 32);
    reg.inc_request_finished(FinishReason::kAborted, 0);
    reg.inc_request_finished(FinishReason::kError, 0);
    reg.add_prefix_cache_hits(100, 40);
    reg.inc_vision_cache(true);
    reg.inc_vision_cache(true);
    reg.inc_vision_cache(false);
    reg.inc_kv_preemption(3);
    reg.record_spec_step(5, 3);
    reg.record_spec_step(7, 7);
    reg.record_ngram_step(4, 3);

    EngineMetrics snap;
    snap.active_requests = 4;
    snap.waiting_requests = 2;
    snap.kv_blocks_used = 150;
    snap.kv_blocks_total = 600;
    snap.cpu_arc_blocks_used = 30;
    snap.cpu_arc_blocks_total = 1000;
    snap.avg_step_ms = 9.42;

    // Adversarial model & family labels with quotes, backslashes, newlines, and CR!
    const std::string bad_model  = "dsv4.1\"flash\\v1\ninjected_metric 999\r";
    const std::string bad_family = "dsv\\41\"fam\nline2";
    const std::string prom = reg.render_prometheus(bad_model, bad_family, snap, 1);

    // Verify escaping & zero metric injection
    const std::string expected_labels =
        "model=\"dsv4.1\\\"flash\\\\v1\\ninjected_metric 999\",family=\"dsv\\\\41\\\"fam\\nline2\"";
    CHECK(prom.find(expected_labels) != std::string::npos,
          "Prometheus label escaping handles quotes, backslashes, LF, and strips CR");
    CHECK(prom.find("\ninjected_metric") == std::string::npos,
          "Escaped newline cannot inject a fake Prometheus metric line");

    // Verify all 4 histograms
    verify_histogram_valid(prom, "sybila_time_to_first_token_seconds",
                           MetricsRegistry::kTtftBuckets.size() + 1, 5, 0.004 + 0.05 + 2.0 + 45.0 + 0.0);
    verify_histogram_valid(prom, "sybila_time_per_output_token_seconds",
                           MetricsRegistry::kTpotBuckets.size() + 1, 3, 0.001 + 0.012 + 0.9);
    verify_histogram_valid(prom, "sybila_e2e_request_latency_seconds",
                           MetricsRegistry::kE2eBuckets.size() + 1, 3, 0.05 + 12.5 + 400.0);
    verify_histogram_valid(prom, "sybila_request_queue_time_seconds",
                           MetricsRegistry::kQueueWaitBuckets.size() + 1, 3, 0.0005 + 0.25 + 120.0);

    // Verify key counters & gauges in rendered output
    CHECK(prom.find("sybila_requests_total{" + expected_labels + "} 2\n") != std::string::npos,
          "sybila_requests_total == 2");
    CHECK(prom.find("sybila_requests_finished_total{" + expected_labels + ",reason=\"stop\"} 1\n") != std::string::npos,
          "sybila_requests_finished_total{reason=stop} == 1");
    CHECK(prom.find("sybila_requests_finished_total{" + expected_labels + ",reason=\"length\"} 1\n") != std::string::npos,
          "sybila_requests_finished_total{reason=length} == 1");
    CHECK(prom.find("sybila_requests_finished_total{" + expected_labels + ",reason=\"aborted\"} 1\n") != std::string::npos,
          "sybila_requests_finished_total{reason=aborted} == 1");
    CHECK(prom.find("sybila_requests_finished_total{" + expected_labels + ",reason=\"error\"} 1\n") != std::string::npos,
          "sybila_requests_finished_total{reason=error} == 1");
    CHECK(prom.find("sybila_prompt_tokens_total{" + expected_labels + "} 384\n") != std::string::npos,
          "sybila_prompt_tokens_total == 384");
    CHECK(prom.find("sybila_generated_tokens_total{" + expected_labels + "} 96\n") != std::string::npos,
          "sybila_generated_tokens_total == 96");
    CHECK(prom.find("sybila_prefix_cache_gpu_hit_tokens_total{" + expected_labels + "} 100\n") != std::string::npos,
          "sybila_prefix_cache_gpu_hit_tokens_total == 100");
    CHECK(prom.find("sybila_prefix_cache_cpu_arc_hit_tokens_total{" + expected_labels + "} 40\n") != std::string::npos,
          "sybila_prefix_cache_cpu_arc_hit_tokens_total == 40");
    CHECK(prom.find("sybila_vision_cache_hits_total{" + expected_labels + "} 2\n") != std::string::npos,
          "sybila_vision_cache_hits_total == 2");
    CHECK(prom.find("sybila_vision_cache_misses_total{" + expected_labels + "} 1\n") != std::string::npos,
          "sybila_vision_cache_misses_total == 1");
    CHECK(prom.find("sybila_kv_preemptions_total{" + expected_labels + "} 3\n") != std::string::npos,
          "sybila_kv_preemptions_total == 3");
    CHECK(prom.find("sybila_spec_draft_tokens_total{" + expected_labels + "} 12\n") != std::string::npos,
          "sybila_spec_draft_tokens_total == 12");
    CHECK(prom.find("sybila_spec_accepted_tokens_total{" + expected_labels + "} 10\n") != std::string::npos,
          "sybila_spec_accepted_tokens_total == 10");
    CHECK(prom.find("sybila_spec_pos_proposed_total{" + expected_labels + ",pos=\"0\"} 2\n") != std::string::npos,
          "spec pos 0 proposed == 2");
    CHECK(prom.find("sybila_spec_pos_accepted_total{" + expected_labels + ",pos=\"2\"} 2\n") != std::string::npos,
          "spec pos 2 accepted == 2");
    CHECK(prom.find("sybila_spec_pos_accepted_total{" + expected_labels + ",pos=\"3\"} 1\n") != std::string::npos,
          "spec pos 3 accepted == 1");
    CHECK(prom.find("sybila_spec_pos_proposed_total{" + expected_labels + ",pos=\"6\"} 1\n") != std::string::npos,
          "spec pos 6 proposed == 1");
    CHECK(prom.find("sybila_ngram_draft_tokens_total{" + expected_labels + "} 4\n") != std::string::npos,
          "sybila_ngram_draft_tokens_total == 4");
    CHECK(prom.find("sybila_ngram_accepted_tokens_total{" + expected_labels + "} 3\n") != std::string::npos,
          "sybila_ngram_accepted_tokens_total == 3");
    CHECK(prom.find("sybila_active_requests{" + expected_labels + "} 4\n") != std::string::npos,
          "sybila_active_requests == 4");
    CHECK(prom.find("sybila_waiting_requests{" + expected_labels + "} 2\n") != std::string::npos,
          "sybila_waiting_requests == 2");
    CHECK(prom.find("sybila_kv_cache_usage_ratio{" + expected_labels + "} 0.25\n") != std::string::npos,
          "sybila_kv_cache_usage_ratio == 0.25");
    CHECK(prom.find("sybila_kv_blocks_used{" + expected_labels + "} 150\n") != std::string::npos,
          "sybila_kv_blocks_used == 150");
    CHECK(prom.find("sybila_kv_blocks_total{" + expected_labels + "} 600\n") != std::string::npos,
          "sybila_kv_blocks_total == 600");
    CHECK(prom.find("sybila_cpu_arc_blocks_used{" + expected_labels + "} 30\n") != std::string::npos,
          "sybila_cpu_arc_blocks_used == 30");
    CHECK(prom.find("sybila_cpu_arc_blocks_total{" + expected_labels + "} 1000\n") != std::string::npos,
          "sybila_cpu_arc_blocks_total == 1000");
    CHECK(prom.find("sybila_avg_step_ms{" + expected_labels + "} 9.42\n") != std::string::npos,
          "sybila_avg_step_ms == 9.42");
    CHECK(prom.find("sybila_sleeping_level{" + expected_labels + "} 1\n") != std::string::npos,
          "sybila_sleeping_level == 1");
}

void test_metrics_concurrent_lockfree_monotonicity() {
    using namespace sybila;

    MetricsRegistry reg;
    constexpr int kThreads = 4;
    constexpr int kOpsPerThread = 5000;
    std::atomic<bool> done{false};
    std::atomic<bool> scrape_ok{true};

    std::thread scraper([&]() {
        EngineMetrics snap;
        while (!done.load(std::memory_order_acquire)) {
            const auto hs = reg.ttft_sec.snapshot();
            for (size_t i = 0; i + 1 < hs.cumulative_buckets.size(); ++i) {
                if (hs.cumulative_buckets[i] > hs.cumulative_buckets[i + 1]) {
                    scrape_ok.store(false, std::memory_order_relaxed);
                }
            }
            if (hs.cumulative_buckets.back() != hs.count) {
                scrape_ok.store(false, std::memory_order_relaxed);
            }
        }
        (void)snap;
    });

    std::vector<std::thread> writers;
    writers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        writers.emplace_back([&, t]() {
            for (int i = 0; i < kOpsPerThread; ++i) {
                const double v = 0.002 * static_cast<double>((i * 17 + t * 31) % 2000);
                reg.observe_ttft(v);
                reg.record_spec_step(5, (i + t) % 6);
                reg.inc_request_started(10);
            }
        });
    }

    for (auto& w : writers) w.join();
    done.store(true, std::memory_order_release);
    scraper.join();

    const uint64_t expected_ops = static_cast<uint64_t>(kThreads * kOpsPerThread);
    CHECK(scrape_ok.load(), "Concurrent live histogram scrapes preserve strict bucket monotonicity");
    CHECK(reg.ttft_sec.snapshot().count == expected_ops,
          "Concurrent lock-free histogram preserves exact total observation count");
    CHECK(reg.requests_total.load() == expected_ops,
          "Concurrent atomic requests_total exact");
    CHECK(reg.prompt_tokens_total.load() == expected_ops * 10ULL,
          "Concurrent atomic prompt_tokens_total exact");
    CHECK(reg.spec_draft_tokens_total.load() == expected_ops * 5ULL,
          "Concurrent atomic spec_draft_tokens_total exact");
}

} // namespace

int main() {
    test_sliding_k_family_presets_and_custom_rungs();
    test_sliding_k_code_prose_code_adaptation_dsv41();
    test_sliding_k_code_prose_code_adaptation_mtp();
    test_sliding_k_slot_isolation_and_batch_selection();
    test_sliding_k_pava_monotonicity_and_online_calibration();
    test_sliding_k_hardware_agnostic_cold_start_2ms_vs_40ms();
    test_sliding_k_nan_inf_safety_and_latency();

    test_ngram_code_diff_and_json_lookup();
    test_ngram_non_matching_recent_and_longest_preference();
    test_ngram_self_overlap_wraparound_and_safety();

    test_metrics_histograms_counters_and_escaping();
    test_metrics_concurrent_lockfree_monotonicity();

    std::printf("test_spec_metrics_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
