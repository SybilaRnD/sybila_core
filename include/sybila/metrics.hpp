#pragma once

#include "sybila/types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

namespace sybila {

// ============================================================================
// Header-Only Lock-Free Prometheus / OpenMetrics Registry (Pure C++20, 0% HIP)
//
// Zero dynamic lock contention on the hot path:
//   - Fixed-bucket histograms store exclusive atomic bin counters and compute
//     cumulative prefix sums on scrape -> mathematically guarantees monotonic
//     buckets (le_0 <= le_1 <= ... <= +Inf == _count) even under concurrency!
//   - All counters use relaxed atomics; NaN/Inf observations are safely ignored.
//   - Emits valid Prometheus/OpenMetrics text format with # HELP, # TYPE,
//     _bucket, _sum, _count, and RFC-compliant label escaping.
// ============================================================================

namespace metrics_detail {

inline std::string escape_prom_label(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '\\')      out.append("\\\\");
        else if (c == '"')  out.append("\\\"");
        else if (c == '\n') out.append("\\n");
        else if (c == '\r') continue; // strip CR to prevent CRLF line injection
        else if (c < 0x20u || c == 0x7Fu) out.push_back(' ');
        else out.push_back(static_cast<char>(c));
    }
    return out;
}

inline std::string format_prom_double(double v) {
    if (!std::isfinite(v)) return "0";
    if (v == 0.0) return "0"; // normalize -0.0 -> 0
    char buf[64];
    const int n = std::snprintf(buf, sizeof(buf), "%.9g", v);
    if (n <= 0) return "0";
    std::string s(buf, static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(buf) - 1))));
    for (char& ch : s) {
        if (ch == ',') ch = '.'; // guard against non-C host LC_NUMERIC
    }
    return s;
}

inline std::string format_prom_bound(double v) {
    if (!std::isfinite(v)) return "+Inf";
    if (v == 0.0) return "0";
    char buf[64];
    const int n = std::snprintf(buf, sizeof(buf), "%.6g", v);
    if (n <= 0) return "0";
    std::string s(buf, static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(buf) - 1))));
    for (char& ch : s) {
        if (ch == ',') ch = '.';
    }
    return s;
}

} // namespace metrics_detail

// Lock-free fixed-bucket Prometheus histogram.
// Stores N finite upper bounds plus an implicit +Inf overflow bucket (N + 1 bins).
template <size_t N>
class FixedHistogram {
public:
    struct Snapshot {
        std::array<uint64_t, N + 1> cumulative_buckets{}; // [0..N-1] finite le, [N] = +Inf
        uint64_t count = 0;
        double   sum   = 0.0;
    };

    explicit FixedHistogram(const std::array<double, N>& upper_bounds) noexcept
        : bounds_(upper_bounds) {
        reset();
    }

    FixedHistogram(const FixedHistogram&) = delete;
    FixedHistogram& operator=(const FixedHistogram&) = delete;

    // Record a finite observation (O(N) tiny branchless scan + 2 relaxed atomics + 1 CAS).
    // NaN / Inf values are ignored; negative values are clamped to 0.0.
    void observe(double value) noexcept {
        if (!std::isfinite(value)) return;
        const double v = (value < 0.0) ? 0.0 : value;

        size_t idx = N;
        for (size_t i = 0; i < N; ++i) {
            if (v <= bounds_[i]) {
                idx = i;
                break;
            }
        }
        bins_[idx].fetch_add(1ULL, std::memory_order_relaxed);
        count_.fetch_add(1ULL, std::memory_order_relaxed);

        // Lock-free atomic double addition via CAS
        double old_sum = sum_.load(std::memory_order_relaxed);
        while (!sum_.compare_exchange_weak(
            old_sum, old_sum + v, std::memory_order_relaxed, std::memory_order_relaxed)) {
        }
    }

    // Take a consistent monotonic snapshot (cumulative[i] <= cumulative[i+1] and +Inf == count).
    Snapshot snapshot() const noexcept {
        Snapshot snap;
        uint64_t running = 0;
        for (size_t i = 0; i <= N; ++i) {
            running += bins_[i].load(std::memory_order_relaxed);
            snap.cumulative_buckets[i] = running;
        }
        snap.count = running;
        const double s = sum_.load(std::memory_order_relaxed);
        snap.sum = std::isfinite(s) ? s : 0.0;
        return snap;
    }

    void reset() noexcept {
        for (auto& b : bins_) {
            b.store(0ULL, std::memory_order_relaxed);
        }
        count_.store(0ULL, std::memory_order_relaxed);
        sum_.store(0.0, std::memory_order_relaxed);
    }

    const std::array<double, N>& bounds() const noexcept { return bounds_; }
    static constexpr size_t num_finite_buckets() noexcept { return N; }

private:
    std::array<double, N>                bounds_;
    std::array<std::atomic<uint64_t>, N + 1> bins_{};
    std::atomic<uint64_t>                count_{0};
    std::atomic<double>                  sum_{0.0};
};

// ============================================================================
// Thread-Safe Unified MetricsRegistry
// ============================================================================

class MetricsRegistry {
public:
    static constexpr std::array<double, 13> kTtftBuckets = {
        0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0
    };
    static constexpr std::array<double, 12> kTpotBuckets = {
        0.001, 0.002, 0.005, 0.01, 0.015, 0.025, 0.05, 0.075, 0.1, 0.2, 0.35, 0.5
    };
    static constexpr std::array<double, 13> kE2eBuckets = {
        0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 300.0
    };
    static constexpr std::array<double, 14> kQueueWaitBuckets = {
        0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0, 30.0, 60.0
    };

    // Histograms (lock-free hot path)
    FixedHistogram<kTtftBuckets.size()>      ttft_sec{kTtftBuckets};
    FixedHistogram<kTpotBuckets.size()>      tpot_sec{kTpotBuckets};
    FixedHistogram<kE2eBuckets.size()>       e2e_sec{kE2eBuckets};
    FixedHistogram<kQueueWaitBuckets.size()> queue_wait_sec{kQueueWaitBuckets};

    // Monotonic atomic counters
    std::atomic<uint64_t> requests_total{0};
    std::atomic<uint64_t> requests_finished_stop{0};
    std::atomic<uint64_t> requests_finished_length{0};
    std::atomic<uint64_t> requests_finished_aborted{0};
    std::atomic<uint64_t> requests_finished_error{0};
    std::atomic<uint64_t> prompt_tokens_total{0};
    std::atomic<uint64_t> generated_tokens_total{0};
    std::atomic<uint64_t> prefix_cache_gpu_hit_tokens{0};
    std::atomic<uint64_t> prefix_cache_cpu_arc_hit_tokens{0};
    std::atomic<uint64_t> vision_cache_hits{0};
    std::atomic<uint64_t> vision_cache_misses{0};
    std::atomic<uint64_t> kv_preemptions_total{0};
    std::atomic<uint64_t> spec_draft_tokens_total{0};
    std::atomic<uint64_t> spec_accepted_tokens_total{0};
    std::array<std::atomic<uint64_t>, kMaxSpecK> spec_pos_accepted{};
    std::array<std::atomic<uint64_t>, kMaxSpecK> spec_pos_proposed{};
    std::atomic<uint64_t> ngram_draft_tokens_total{0};
    std::atomic<uint64_t> ngram_accepted_tokens_total{0};

    MetricsRegistry() noexcept {
        for (int i = 0; i < kMaxSpecK; ++i) {
            spec_pos_accepted[static_cast<size_t>(i)].store(0ULL, std::memory_order_relaxed);
            spec_pos_proposed[static_cast<size_t>(i)].store(0ULL, std::memory_order_relaxed);
        }
    }

    MetricsRegistry(const MetricsRegistry&) = delete;
    MetricsRegistry& operator=(const MetricsRegistry&) = delete;

    // ------------------------------------------------------------------------
    // Ergonomic Lock-Free Recording Helpers
    // ------------------------------------------------------------------------

    void observe_ttft(double sec) noexcept       { ttft_sec.observe(sec); }
    void observe_tpot(double sec) noexcept       { tpot_sec.observe(sec); }
    void observe_e2e(double sec) noexcept        { e2e_sec.observe(sec); }
    void observe_queue_wait(double sec) noexcept { queue_wait_sec.observe(sec); }

    void inc_request_started(uint64_t prompt_tokens = 0) noexcept {
        requests_total.fetch_add(1ULL, std::memory_order_relaxed);
        if (prompt_tokens > 0) {
            prompt_tokens_total.fetch_add(prompt_tokens, std::memory_order_relaxed);
        }
    }

    void inc_request_finished(FinishReason reason, uint64_t gen_tokens = 0) noexcept {
        switch (reason) {
            case FinishReason::kStop:
                requests_finished_stop.fetch_add(1ULL, std::memory_order_relaxed);
                break;
            case FinishReason::kLength:
                requests_finished_length.fetch_add(1ULL, std::memory_order_relaxed);
                break;
            case FinishReason::kAborted:
                requests_finished_aborted.fetch_add(1ULL, std::memory_order_relaxed);
                break;
            case FinishReason::kError:
            default:
                requests_finished_error.fetch_add(1ULL, std::memory_order_relaxed);
                break;
        }
        if (gen_tokens > 0) {
            generated_tokens_total.fetch_add(gen_tokens, std::memory_order_relaxed);
        }
    }

    void add_prompt_tokens(uint64_t n) noexcept {
        if (n > 0) prompt_tokens_total.fetch_add(n, std::memory_order_relaxed);
    }

    void add_generated_tokens(uint64_t n) noexcept {
        if (n > 0) generated_tokens_total.fetch_add(n, std::memory_order_relaxed);
    }

    void add_prefix_cache_hits(uint64_t gpu_tokens, uint64_t cpu_arc_tokens = 0) noexcept {
        if (gpu_tokens > 0) {
            prefix_cache_gpu_hit_tokens.fetch_add(gpu_tokens, std::memory_order_relaxed);
        }
        if (cpu_arc_tokens > 0) {
            prefix_cache_cpu_arc_hit_tokens.fetch_add(cpu_arc_tokens, std::memory_order_relaxed);
        }
    }

    void inc_vision_cache(bool hit) noexcept {
        if (hit) {
            vision_cache_hits.fetch_add(1ULL, std::memory_order_relaxed);
        } else {
            vision_cache_misses.fetch_add(1ULL, std::memory_order_relaxed);
        }
    }

    void inc_kv_preemption(uint64_t n = 1) noexcept {
        if (n > 0) kv_preemptions_total.fetch_add(n, std::memory_order_relaxed);
    }

    void record_spec_step(int k_proposed, int n_accepted) noexcept {
        if (k_proposed <= 0) return;
        const int k = std::clamp(k_proposed, 0, kMaxSpecK);
        const int a = std::clamp(n_accepted, 0, k);
        spec_draft_tokens_total.fetch_add(static_cast<uint64_t>(k), std::memory_order_relaxed);
        if (a > 0) {
            spec_accepted_tokens_total.fetch_add(static_cast<uint64_t>(a), std::memory_order_relaxed);
        }
        for (int i = 0; i < k; ++i) {
            spec_pos_proposed[static_cast<size_t>(i)].fetch_add(1ULL, std::memory_order_relaxed);
        }
        for (int i = 0; i < a; ++i) {
            spec_pos_accepted[static_cast<size_t>(i)].fetch_add(1ULL, std::memory_order_relaxed);
        }
    }

    void record_ngram_step(int k_proposed, int n_accepted) noexcept {
        if (k_proposed <= 0) return;
        const int a = std::clamp(n_accepted, 0, k_proposed);
        ngram_draft_tokens_total.fetch_add(static_cast<uint64_t>(k_proposed), std::memory_order_relaxed);
        if (a > 0) {
            ngram_accepted_tokens_total.fetch_add(static_cast<uint64_t>(a), std::memory_order_relaxed);
        }
    }

    void reset() noexcept {
        ttft_sec.reset();
        tpot_sec.reset();
        e2e_sec.reset();
        queue_wait_sec.reset();
        requests_total.store(0ULL, std::memory_order_relaxed);
        requests_finished_stop.store(0ULL, std::memory_order_relaxed);
        requests_finished_length.store(0ULL, std::memory_order_relaxed);
        requests_finished_aborted.store(0ULL, std::memory_order_relaxed);
        requests_finished_error.store(0ULL, std::memory_order_relaxed);
        prompt_tokens_total.store(0ULL, std::memory_order_relaxed);
        generated_tokens_total.store(0ULL, std::memory_order_relaxed);
        prefix_cache_gpu_hit_tokens.store(0ULL, std::memory_order_relaxed);
        prefix_cache_cpu_arc_hit_tokens.store(0ULL, std::memory_order_relaxed);
        vision_cache_hits.store(0ULL, std::memory_order_relaxed);
        vision_cache_misses.store(0ULL, std::memory_order_relaxed);
        kv_preemptions_total.store(0ULL, std::memory_order_relaxed);
        spec_draft_tokens_total.store(0ULL, std::memory_order_relaxed);
        spec_accepted_tokens_total.store(0ULL, std::memory_order_relaxed);
        for (int i = 0; i < kMaxSpecK; ++i) {
            spec_pos_accepted[static_cast<size_t>(i)].store(0ULL, std::memory_order_relaxed);
            spec_pos_proposed[static_cast<size_t>(i)].store(0ULL, std::memory_order_relaxed);
        }
        ngram_draft_tokens_total.store(0ULL, std::memory_order_relaxed);
        ngram_accepted_tokens_total.store(0ULL, std::memory_order_relaxed);
    }

    // ------------------------------------------------------------------------
    // Prometheus / OpenMetrics Text Exposition Renderer
    // ------------------------------------------------------------------------
    std::string render_prometheus(const std::string& model_label,
                                  const std::string& family_label,
                                  const EngineMetrics& snap,
                                  int sleep_level = 0) const {
        const std::string m_esc = metrics_detail::escape_prom_label(model_label);
        const std::string f_esc = metrics_detail::escape_prom_label(family_label);
        const std::string base_labels = "model=\"" + m_esc + "\",family=\"" + f_esc + "\"";

        std::string out;
        out.reserve(16384);

        auto emit_header = [&](const char* name, const char* help, const char* type) {
            out.append("# HELP ").append(name).append(" ").append(help).append("\n");
            out.append("# TYPE ").append(name).append(" ").append(type).append("\n");
        };

        auto emit_counter_u64 = [&](const char* name, const char* help, uint64_t val) {
            emit_header(name, help, "counter");
            out.append(name).append("{").append(base_labels).append("} ")
               .append(std::to_string(val)).append("\n");
        };

        auto emit_gauge_u64 = [&](const char* name, const char* help, uint64_t val) {
            emit_header(name, help, "gauge");
            out.append(name).append("{").append(base_labels).append("} ")
               .append(std::to_string(val)).append("\n");
        };

        auto emit_gauge_i64 = [&](const char* name, const char* help, int64_t val) {
            emit_header(name, help, "gauge");
            out.append(name).append("{").append(base_labels).append("} ")
               .append(std::to_string(val)).append("\n");
        };

        auto emit_gauge_f64 = [&](const char* name, const char* help, double val) {
            emit_header(name, help, "gauge");
            out.append(name).append("{").append(base_labels).append("} ")
               .append(metrics_detail::format_prom_double(val)).append("\n");
        };

        auto emit_histogram = [&](const char* name, const char* help, const auto& hist) {
            const auto hs = hist.snapshot();
            const auto& bounds = hist.bounds();
            emit_header(name, help, "histogram");
            for (size_t i = 0; i < bounds.size(); ++i) {
                out.append(name).append("_bucket{").append(base_labels)
                   .append(",le=\"").append(metrics_detail::format_prom_bound(bounds[i]))
                   .append("\"} ").append(std::to_string(hs.cumulative_buckets[i])).append("\n");
            }
            out.append(name).append("_bucket{").append(base_labels)
               .append(",le=\"+Inf\"} ").append(std::to_string(hs.cumulative_buckets[bounds.size()])).append("\n");
            out.append(name).append("_sum{").append(base_labels).append("} ")
               .append(metrics_detail::format_prom_double(hs.sum)).append("\n");
            out.append(name).append("_count{").append(base_labels).append("} ")
               .append(std::to_string(hs.count)).append("\n");
        };

        // 1. Latency histograms
        emit_histogram("sybila_time_to_first_token_seconds",
                       "Time to first token latency in seconds.",
                       ttft_sec);
        emit_histogram("sybila_time_per_output_token_seconds",
                       "Time per output token (inter-token latency) in seconds.",
                       tpot_sec);
        emit_histogram("sybila_e2e_request_latency_seconds",
                       "End-to-end request latency in seconds.",
                       e2e_sec);
        emit_histogram("sybila_request_queue_time_seconds",
                       "Time spent waiting in the scheduler queue in seconds.",
                       queue_wait_sec);

        // 2. Request & token counters (harmonized with EngineMetrics snapshot)
        const uint64_t req_tot = std::max(requests_total.load(std::memory_order_relaxed),
                                          snap.total_requests);
        const uint64_t p_toks  = std::max(prompt_tokens_total.load(std::memory_order_relaxed),
                                          snap.total_prompt_tokens);
        const uint64_t g_toks  = std::max(generated_tokens_total.load(std::memory_order_relaxed),
                                          snap.total_gen_tokens);
        const uint64_t gpu_hit = std::max(prefix_cache_gpu_hit_tokens.load(std::memory_order_relaxed),
                                          snap.prefix_cache_gpu_hits);
        const uint64_t cpu_hit = std::max(prefix_cache_cpu_arc_hit_tokens.load(std::memory_order_relaxed),
                                          snap.prefix_cache_cpu_hits);

        emit_counter_u64("sybila_requests_total",
                         "Total number of requests received.",
                         req_tot);

        emit_header("sybila_requests_finished_total",
                    "Total number of finished requests partitioned by finish reason.",
                    "counter");
        out.append("sybila_requests_finished_total{").append(base_labels)
           .append(",reason=\"stop\"} ")
           .append(std::to_string(requests_finished_stop.load(std::memory_order_relaxed))).append("\n");
        out.append("sybila_requests_finished_total{").append(base_labels)
           .append(",reason=\"length\"} ")
           .append(std::to_string(requests_finished_length.load(std::memory_order_relaxed))).append("\n");
        out.append("sybila_requests_finished_total{").append(base_labels)
           .append(",reason=\"aborted\"} ")
           .append(std::to_string(requests_finished_aborted.load(std::memory_order_relaxed))).append("\n");
        out.append("sybila_requests_finished_total{").append(base_labels)
           .append(",reason=\"error\"} ")
           .append(std::to_string(requests_finished_error.load(std::memory_order_relaxed))).append("\n");

        emit_counter_u64("sybila_prompt_tokens_total",
                         "Total prompt tokens processed.",
                         p_toks);
        emit_counter_u64("sybila_generated_tokens_total",
                         "Total output tokens generated.",
                         g_toks);
        emit_counter_u64("sybila_prefix_cache_gpu_hit_tokens_total",
                         "Total prompt tokens served from GPU RadixPrefixCache.",
                         gpu_hit);
        emit_counter_u64("sybila_prefix_cache_cpu_arc_hit_tokens_total",
                         "Total prompt tokens served from /dev/shm CPU ARC offload cache.",
                         cpu_hit);

        const uint64_t vis_hits = vision_cache_hits.load(std::memory_order_relaxed);
        const uint64_t vis_miss = vision_cache_misses.load(std::memory_order_relaxed);
        emit_counter_u64("sybila_vision_cache_hits_total",
                         "Total multimodal vision embedding cache hits.",
                         vis_hits);
        emit_counter_u64("sybila_vision_cache_misses_total",
                         "Total multimodal vision embedding cache misses.",
                         vis_miss);
        emit_counter_u64("sybila_kv_preemptions_total",
                         "Total KV-cache request preemptions.",
                         kv_preemptions_total.load(std::memory_order_relaxed));

        // 3. Speculative decoding & N-gram lookup counters
        const uint64_t spec_draft = spec_draft_tokens_total.load(std::memory_order_relaxed);
        const uint64_t spec_acc   = spec_accepted_tokens_total.load(std::memory_order_relaxed);
        emit_counter_u64("sybila_spec_draft_tokens_total",
                         "Total speculative draft tokens proposed.",
                         spec_draft);
        emit_counter_u64("sybila_spec_accepted_tokens_total",
                         "Total speculative draft tokens accepted.",
                         spec_acc);

        emit_header("sybila_spec_pos_proposed_total",
                    "Total speculative draft proposals per draft position.",
                    "counter");
        for (int i = 0; i < kMaxSpecK; ++i) {
            out.append("sybila_spec_pos_proposed_total{").append(base_labels)
               .append(",pos=\"").append(std::to_string(i)).append("\"} ")
               .append(std::to_string(spec_pos_proposed[static_cast<size_t>(i)].load(std::memory_order_relaxed)))
               .append("\n");
        }

        emit_header("sybila_spec_pos_accepted_total",
                    "Total speculative draft acceptances per draft position.",
                    "counter");
        for (int i = 0; i < kMaxSpecK; ++i) {
            out.append("sybila_spec_pos_accepted_total{").append(base_labels)
               .append(",pos=\"").append(std::to_string(i)).append("\"} ")
               .append(std::to_string(spec_pos_accepted[static_cast<size_t>(i)].load(std::memory_order_relaxed)))
               .append("\n");
        }

        emit_counter_u64("sybila_ngram_draft_tokens_total",
                         "Total prompt-lookup n-gram draft tokens proposed.",
                         ngram_draft_tokens_total.load(std::memory_order_relaxed));
        emit_counter_u64("sybila_ngram_accepted_tokens_total",
                         "Total prompt-lookup n-gram draft tokens accepted.",
                         ngram_accepted_tokens_total.load(std::memory_order_relaxed));

        // 4. Instantaneous gauges from EngineMetrics snapshot & sleep state
        const double kv_usage_ratio = (snap.kv_blocks_total > 0)
            ? (static_cast<double>(snap.kv_blocks_used) / static_cast<double>(snap.kv_blocks_total))
            : 0.0;
        const double spec_accept_rate = (spec_draft > 0)
            ? (static_cast<double>(spec_acc) / static_cast<double>(spec_draft))
            : 0.0;
        const double vision_hit_rate = (vis_hits + vis_miss > 0)
            ? (static_cast<double>(vis_hits) / static_cast<double>(vis_hits + vis_miss))
            : 0.0;

        emit_gauge_u64("sybila_active_requests",
                       "Number of currently active requests in flight.",
                       snap.active_requests);
        emit_gauge_u64("sybila_waiting_requests",
                       "Number of requests currently queued waiting for admission.",
                       snap.waiting_requests);
        emit_gauge_f64("sybila_kv_cache_usage_ratio",
                       "Fraction of GPU paged KV-cache blocks currently in use (0..1).",
                       kv_usage_ratio);
        emit_gauge_u64("sybila_kv_blocks_used",
                       "Number of GPU paged KV-cache blocks currently allocated.",
                       snap.kv_blocks_used);
        emit_gauge_u64("sybila_kv_blocks_total",
                       "Total GPU paged KV-cache block capacity.",
                       snap.kv_blocks_total);
        emit_gauge_u64("sybila_cpu_arc_blocks_used",
                       "Number of /dev/shm CPU ARC offload blocks currently used.",
                       snap.cpu_arc_blocks_used);
        emit_gauge_u64("sybila_cpu_arc_blocks_total",
                       "Total /dev/shm CPU ARC offload block capacity.",
                       snap.cpu_arc_blocks_total);
        emit_gauge_f64("sybila_avg_step_ms",
                       "Average engine decode step latency in milliseconds.",
                       snap.avg_step_ms);
        emit_gauge_i64("sybila_sleeping_level",
                       "Current weight offload sleep level (0=awake, 1=host RAM, 2=disk/unloaded).",
                       static_cast<int64_t>(sleep_level));
        emit_gauge_f64("sybila_spec_accept_rate",
                       "Cumulative speculative draft acceptance ratio (0..1).",
                       spec_accept_rate);
        emit_gauge_f64("sybila_vision_cache_hit_rate",
                       "Cumulative vision embedding cache hit ratio (0..1).",
                       vision_hit_rate);

        return out;
    }
};

} // namespace sybila
