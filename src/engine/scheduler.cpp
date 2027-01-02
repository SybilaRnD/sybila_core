#include "sybila/engine.hpp"
#include "sybila/grammar.hpp"
#include "sybila/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <future>
#include <mutex>
#include <thread>
#include <vector>

namespace sybila {

namespace {

inline uint64_t next_sched_seed() noexcept {
    static std::atomic<uint64_t> s{0x535942494C415343ULL};
    return splitmix64(s.fetch_add(1ULL, std::memory_order_relaxed));
}

inline bool is_stop_tok(int32_t tok, const ModelManifest& m, const SamplingParams& sp, bool stop_on_eos) noexcept {
    if (sp.ignore_eos) return false;
    if (stop_on_eos && m.is_eos_token(tok)) return true;
    for (int32_t st : sp.stop_token_ids) {
        if (tok == st) return true;
    }
    return false;
}

inline Digest256 resolve_block_mm_tag(const MultimodalInput& mm, int block_end_pos) noexcept {
    if (!mm.image_spans.empty()) {
        return compute_prefix_mm_tag(mm.image_spans, block_end_pos);
    }
    if (!is_zero_digest256(mm.mm_tag)) {
        return mm.mm_tag;
    }
    return kZeroDigest256;
}

} // namespace

// ============================================================================
// Iteration-Level Continuous Batching Scheduler (SybilaEngine::SchedulerImpl)
// Wave-2 Unified Features:
//   - Priority + Aging Queue (+1 priority per 5s wait) + short-prompt SLA tie-break
//   - Adaptive prefill_chunk_size (512 under active decode, full chunk when idle)
//   - KV Preemption with /dev/shm ARC offload + non-duplicate recompute resume
//   - Grammar Bitmask Constrained Decoding + Jump-Forward + static logit_bias
//   - Exact FP32 logprobs / top_logprobs / prompt_logprobs + on_token_ex
//   - Adaptive Sliding-K v21 + Zero-Weight Prompt Lookup N-gram Speculation
//   - Parallel Best-of-N (n > 1) sharing zero-copy COW RadixPrefixCache prefill
//   - Clean drain_and_stop() for L1/L2 Engine Sleep/Wake + Prometheus MetricsRegistry
// ============================================================================

struct SybilaEngine::SchedulerImpl {
    enum class SlotState : uint8_t { kFree = 0, kPrefill = 1, kDecode = 2 };

    struct PendingJob {
        AsyncRequest                          req;
        std::promise<GenerateResult>          promise;
        std::chrono::steady_clock::time_point t_submit;
        uint64_t                              submit_seq = 0;
        int                                   branch_idx = 0;
        bool                                  is_preempted = false;
        bool                                  count_prompt_tokens = true;
        bool                                  report_request_finish = true;

        // State preserved across KV preemption -> resume (zero lost/duplicated tokens!)
        std::vector<int32_t>                  orig_prompt;
        uint64_t                              saved_seed = 0ULL;
        uint64_t                              saved_rng_step = 0ULL;
        bool                                  saved_first_token_emitted = false;
        std::chrono::steady_clock::time_point saved_t_decode_start;
        GenerateResult                        saved_res;
        grammar::GrammarMatcher               saved_matcher;

        // Coordinated Best-of-N siblings released immediately after branch 0 prefills & snapshots!
        std::vector<PendingJob>               deferred_siblings;
    };

    struct ActiveSlot {
        int                  slot_id        = -1;
        SlotState            state          = SlotState::kFree;
        int                  priority       = 0;
        int                  branch_idx     = 0;
        uint64_t             admit_seq      = 0;
        bool                 report_request_finish = true;
        std::vector<int32_t> orig_prompt;    // immutable original prompt tokens
        std::vector<int32_t> prompt;         // active prefill buffer (orig_prompt or recompute_tokens)
        int                  max_new_tokens = 256;
        bool                 stop_on_eos    = true;
        int                  sys_anchor_len = 0;
        SamplingParams       sampling;
        uint64_t             effective_seed = 0ULL;
        uint64_t             rng_step       = 0ULL;
        TokenCallback        on_token;
        TokenLogprobCallback on_token_ex;
        MultimodalInput      mm;
        bool                 is_mm          = false;
        bool                 has_mrope      = false;
        int64_t              rope_delta     = 0;

        // Dynamic Multi-LoRA state (slot_id == -1 / uid == 0 -> base model, 0 overhead!)
        std::string          lora_name;
        int                  lora_slot_id   = -1;
        uint64_t             lora_uid       = 0;

        // Grammar constrained decoding + Jump-Forward state
        std::shared_ptr<const grammar::CompiledGrammar> grammar;
        const grammar::VocabIndex*                      vocab_index    = nullptr;
        grammar::GrammarMatcher                         matcher;
        bool                 has_grammar      = false;
        bool                 has_logit_bias   = false;
        bool                 is_jf_continue   = false;
        std::vector<int32_t> jf_feed_tokens;
        int                  jf_feed_base_pos = 0;
        int                  jf_feed_pos      = 0;

        bool                 is_resumed_preemption = false;
        bool                 first_token_emitted   = false;
        int                  hit_entry_idx         = -1;
        int                  prefill_pos           = 0;
        int32_t              committed_slot        = 0;
        std::vector<int>     ckpts;
        size_t               ckpt_idx              = 0;
        int                  cur_seq_len           = 0;
        int32_t              next_anchor           = 0;
        bool                 drafts_ready          = false;
        int                  num_pending_drafts    = 0;
        int32_t              pending_drafts[kMaxSpecK] = {};

        std::chrono::steady_clock::time_point t_submit;
        std::chrono::steady_clock::time_point t_decode_start;
        std::chrono::steady_clock::time_point t_last_tok;
        GenerateResult                        res;
        std::promise<GenerateResult>          promise;
        std::vector<PendingJob>               deferred_siblings;

        bool needs_full_logits() const noexcept {
            return sampling.needs_full_logits() || has_grammar;
        }

        void reset(int id) {
            slot_id               = id;
            state                 = SlotState::kFree;
            priority              = 0;
            branch_idx            = 0;
            admit_seq             = 0;
            report_request_finish = true;
            orig_prompt.clear();
            prompt.clear();
            max_new_tokens        = 256;
            stop_on_eos           = true;
            sys_anchor_len        = 0;
            sampling              = SamplingParams{};
            effective_seed        = 0ULL;
            rng_step              = 0ULL;
            on_token              = nullptr;
            on_token_ex           = nullptr;
            mm                    = MultimodalInput{};
            is_mm                 = false;
            has_mrope             = false;
            rope_delta            = 0;
            lora_name.clear();
            lora_slot_id          = -1;
            lora_uid              = 0;
            grammar.reset();
            vocab_index           = nullptr;
            matcher               = grammar::GrammarMatcher{};
            has_grammar           = false;
            has_logit_bias        = false;
            is_jf_continue        = false;
            jf_feed_tokens.clear();
            jf_feed_base_pos      = 0;
            jf_feed_pos           = 0;
            is_resumed_preemption = false;
            first_token_emitted   = false;
            hit_entry_idx         = -1;
            prefill_pos           = 0;
            committed_slot        = 0;
            ckpts.clear();
            ckpt_idx              = 0;
            cur_seq_len           = 0;
            next_anchor           = 0;
            drafts_ready          = false;
            num_pending_drafts    = 0;
            std::memset(pending_drafts, 0, sizeof(pending_drafts));
            res                   = GenerateResult{};
            deferred_siblings.clear();
        }
    };

    SybilaEngine&           eng;
    std::mutex              mu;
    std::condition_variable cv;
    std::deque<PendingJob>  waiting;
    std::vector<ActiveSlot> slots;
    std::atomic<bool>       running{false};
    std::atomic<bool>       stop_req{false};
    std::atomic<bool>       drain_req{false};
    std::thread             worker;
    int                     mm_rr_cursor = 0; // Round-robin multimodal prefill cursor (Audit Q10!)
    uint64_t                next_submit_seq = 1ULL;
    uint64_t                next_admit_seq  = 1ULL;

    // Telemetry counters
    std::atomic<uint64_t> total_requests{0};
    std::atomic<uint64_t> total_prompt_tokens{0};
    std::atomic<uint64_t> total_gen_tokens{0};
    std::atomic<uint64_t> gpu_prefix_hits{0};
    std::atomic<uint64_t> cpu_prefix_hits{0};
    std::atomic<uint64_t> active_count{0};
    std::atomic<double>   last_step_ms{0.0};
    std::atomic<double>   sum_step_ms{0.0};
    std::atomic<uint64_t> step_count{0};

    explicit SchedulerImpl(SybilaEngine& e) : eng(e) {
        slots.resize(static_cast<size_t>(eng.ctx_.cfg.max_batch_size));
        for (int i = 0; i < static_cast<int>(slots.size()); ++i) {
            slots[static_cast<size_t>(i)].reset(i);
        }
    }

    ~SchedulerImpl() { stop(); }

    bool is_running() const noexcept {
        return running.load(std::memory_order_acquire);
    }

    void start() {
        bool expected = false;
        if (!running.compare_exchange_strong(expected, true)) return;
        stop_req.store(false, std::memory_order_release);
        drain_req.store(false, std::memory_order_release);
        worker = std::thread(&SchedulerImpl::loop, this);
    }

    void cancel_pending_job(PendingJob& j, FinishReason reason) {
        cancel_deferred_siblings(j.deferred_siblings, reason);
        GenerateResult out = j.is_preempted ? std::move(j.saved_res) : GenerateResult{};
        if (out.output_tokens.empty()) out.output_tokens.resize(1);
        if (out.finish_reasons.empty()) out.finish_reasons.assign(1, reason);
        else out.finish_reasons[0] = reason;
        if (j.report_request_finish) {
            const auto now = std::chrono::steady_clock::now();
            eng.metrics_reg_.observe_e2e(
                std::chrono::duration<double>(now - j.t_submit).count());
            eng.metrics_reg_.inc_request_finished(reason, 0);
        }
        j.promise.set_value(std::move(out));
    }

    void cancel_deferred_siblings(std::vector<PendingJob>& sibs, FinishReason reason) {
        for (auto& sj : sibs) {
            GenerateResult out;
            out.output_tokens.resize(1);
            out.finish_reasons.assign(1, reason);
            sj.promise.set_value(std::move(out));
        }
        sibs.clear();
    }

    void release_deferred_siblings(ActiveSlot& sl) {
        if (sl.deferred_siblings.empty()) return;
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = sl.deferred_siblings.rbegin(); it != sl.deferred_siblings.rend(); ++it) {
            waiting.push_front(std::move(*it));
        }
        sl.deferred_siblings.clear();
        cv.notify_all();
    }

    void stop() {
        if (!running.load(std::memory_order_acquire)) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop_req.store(true, std::memory_order_release);
            drain_req.store(false, std::memory_order_release);
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
        running.store(false, std::memory_order_release);

        // Drain any unstarted waiting jobs cleanly on shutdown
        std::lock_guard<std::mutex> lk(mu);
        while (!waiting.empty()) {
            PendingJob j = std::move(waiting.front());
            waiting.pop_front();
            cancel_pending_job(j, FinishReason::kAborted);
        }
    }

    void drain_and_stop() {
        if (!running.load(std::memory_order_acquire)) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            drain_req.store(true, std::memory_order_release);
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
        running.store(false, std::memory_order_release);
        drain_req.store(false, std::memory_order_release);
    }

    static bool emit_token_cb(const ActiveSlot& sl, int32_t tok, const TokenLogprobInfo* lp) {
        if (sl.on_token_ex) return sl.on_token_ex(sl.branch_idx, tok, lp);
        if (sl.on_token)    return sl.on_token(sl.branch_idx, tok);
        return true;
    }

    GenerateResult submit_and_wait(AsyncRequest req) {
        const int n_branches = std::clamp(req.n, 1, 8);
        if (stop_req.load(std::memory_order_acquire) ||
            drain_req.load(std::memory_order_acquire) ||
            eng.sleep_level_.load(std::memory_order_acquire) != 0 ||
            eng.sleep_draining_.load(std::memory_order_acquire)) {
            GenerateResult err;
            err.output_tokens.resize(static_cast<size_t>(n_branches));
            err.finish_reasons.assign(static_cast<size_t>(n_branches), FinishReason::kError);
            return err;
        }
        if (!running.load(std::memory_order_acquire)) start();

        const auto t_now = std::chrono::steady_clock::now();

        if (n_branches == 1) {
            std::promise<GenerateResult> prom;
            std::future<GenerateResult> fut = prom.get_future();
            {
                std::lock_guard<std::mutex> lk(mu);
                if (stop_req.load(std::memory_order_acquire) ||
                    drain_req.load(std::memory_order_acquire) ||
                    eng.sleep_level_.load(std::memory_order_acquire) != 0 ||
                    eng.sleep_draining_.load(std::memory_order_acquire)) {
                    GenerateResult err;
                    err.output_tokens.resize(1);
                    err.finish_reasons.assign(1, FinishReason::kError);
                    return err;
                }
                PendingJob job;
                job.req                   = std::move(req);
                job.promise               = std::move(prom);
                job.t_submit              = t_now;
                job.submit_seq            = next_submit_seq++;
                job.branch_idx            = 0;
                job.is_preempted          = false;
                job.count_prompt_tokens   = true;
                job.report_request_finish = true;
                waiting.push_back(std::move(job));
                total_requests.fetch_add(1, std::memory_order_relaxed);
                eng.metrics_reg_.inc_request_started(0);
            }
            cv.notify_one();
            return fut.get();
        }

        // Parallel Best-of-N (n in [2..8]):
        // Branch 0 prefills first & snapshots prompt into RadixPrefixCache (zero-copy COW KV +
        // recurrent state), then releases sibling branches 1..n-1 with distinct deterministic
        // seeds to decode in parallel inside the same continuous batch!
        const uint64_t base_seed = req.sampling.has_seed ? req.sampling.seed : next_sched_seed();
        const bool want_logprobs = req.sampling.logprobs;
        const bool want_prompt_lp = req.sampling.prompt_logprobs;

        std::vector<std::future<GenerateResult>> futs;
        futs.reserve(static_cast<size_t>(n_branches));

        PendingJob root_job;
        root_job.t_submit              = t_now;
        root_job.branch_idx            = 0;
        root_job.is_preempted          = false;
        root_job.count_prompt_tokens   = true;
        root_job.report_request_finish = false; // aggregated request reports once after all N branches!
        root_job.req                   = req;
        root_job.req.n                 = 1;
        root_job.req.sampling.has_seed = true;
        root_job.req.sampling.seed     = base_seed;
        {
            std::promise<GenerateResult> p0;
            futs.push_back(p0.get_future());
            root_job.promise = std::move(p0);
        }

        root_job.deferred_siblings.reserve(static_cast<size_t>(n_branches - 1));
        for (int b = 1; b < n_branches; ++b) {
            PendingJob sj;
            sj.t_submit                     = t_now;
            sj.branch_idx                   = b;
            sj.is_preempted                 = false;
            sj.count_prompt_tokens          = false; // shared prompt already counted on branch 0
            sj.report_request_finish        = false;
            sj.req                          = req;
            sj.req.n                        = 1;
            sj.req.sampling.has_seed        = true;
            sj.req.sampling.seed            = base_seed + static_cast<uint64_t>(b) * 0x9E3779B97F4A7C15ULL;
            sj.req.sampling.prompt_logprobs = false; // branch 0 computes prompt_token_logprobs once
            std::promise<GenerateResult> pb;
            futs.push_back(pb.get_future());
            sj.promise = std::move(pb);
            root_job.deferred_siblings.push_back(std::move(sj));
        }

        {
            std::lock_guard<std::mutex> lk(mu);
            if (stop_req.load(std::memory_order_acquire) ||
                drain_req.load(std::memory_order_acquire) ||
                eng.sleep_level_.load(std::memory_order_acquire) != 0 ||
                eng.sleep_draining_.load(std::memory_order_acquire)) {
                GenerateResult err;
                err.output_tokens.resize(static_cast<size_t>(n_branches));
                err.finish_reasons.assign(static_cast<size_t>(n_branches), FinishReason::kError);
                return err;
            }
            root_job.submit_seq = next_submit_seq++;
            for (auto& sj : root_job.deferred_siblings) {
                sj.submit_seq = next_submit_seq++;
            }
            waiting.push_back(std::move(root_job));
            total_requests.fetch_add(1, std::memory_order_relaxed);
            eng.metrics_reg_.inc_request_started(0);
        }
        cv.notify_one();

        GenerateResult agg;
        agg.output_tokens.resize(static_cast<size_t>(n_branches));
        agg.finish_reasons.assign(static_cast<size_t>(n_branches), FinishReason::kError);
        if (want_logprobs) {
            agg.output_logprobs.resize(static_cast<size_t>(n_branches));
        }

        double max_decode_ms = 0.0;
        int    max_steps     = 0;
        for (int b = 0; b < n_branches; ++b) {
            GenerateResult rb = futs[static_cast<size_t>(b)].get();
            if (!rb.output_tokens.empty()) {
                agg.output_tokens[static_cast<size_t>(b)] = std::move(rb.output_tokens[0]);
            }
            if (!rb.finish_reasons.empty()) {
                agg.finish_reasons[static_cast<size_t>(b)] = rb.finish_reasons[0];
            }
            if (want_logprobs && !rb.output_logprobs.empty()) {
                agg.output_logprobs[static_cast<size_t>(b)] = std::move(rb.output_logprobs[0]);
            }
            if (b == 0) {
                agg.ttft_ms = rb.ttft_ms;
                if (want_prompt_lp) {
                    agg.prompt_token_logprobs = std::move(rb.prompt_token_logprobs);
                }
            }
            agg.total_tokens            += rb.total_tokens;
            agg.prefix_cache_hit_tokens += rb.prefix_cache_hit_tokens;
            agg.cpu_arc_hit_tokens      += rb.cpu_arc_hit_tokens;
            agg.jump_forward_tokens     += rb.jump_forward_tokens;
            agg.ngram_accepted_tokens   += rb.ngram_accepted_tokens;
            agg.kv_preemptions          += rb.kv_preemptions;
            if (rb.decode_ms > max_decode_ms) max_decode_ms = rb.decode_ms;
            if (rb.total_steps > max_steps)   max_steps     = rb.total_steps;
        }
        agg.decode_ms   = max_decode_ms;
        agg.total_steps = max_steps;
        if (agg.decode_ms > 0.0 && agg.total_tokens > n_branches) {
            agg.decode_tok_s   = static_cast<double>(agg.total_tokens - n_branches) * 1000.0 / agg.decode_ms;
            agg.per_user_tok_s = agg.decode_tok_s / static_cast<double>(n_branches);
        }
        if (agg.total_steps > 0) {
            agg.step_ms     = agg.decode_ms / static_cast<double>(agg.total_steps);
            agg.mean_accept = static_cast<double>(std::max(0, agg.total_tokens - n_branches)) /
                              static_cast<double>(agg.total_steps * n_branches);
        }

        const auto t_end = std::chrono::steady_clock::now();
        eng.metrics_reg_.observe_e2e(std::chrono::duration<double>(t_end - t_now).count());
        FinishReason agg_fr = FinishReason::kStop;
        for (FinishReason fr : agg.finish_reasons) {
            if (fr == FinishReason::kError)   { agg_fr = FinishReason::kError;   break; }
            if (fr == FinishReason::kAborted) { agg_fr = FinishReason::kAborted; break; }
            if (fr == FinishReason::kLength)  { agg_fr = FinishReason::kLength; }
        }
        eng.metrics_reg_.inc_request_finished(agg_fr, 0);
        return agg;
    }

    void finish_slot(ActiveSlot& sl, FinishReason reason) {
        const auto now = std::chrono::steady_clock::now();
        // If branch 0 failed/aborted before releasing Best-of-N siblings, cancel them so submit_and_wait never hangs!
        if (!sl.deferred_siblings.empty()) {
            cancel_deferred_siblings(sl.deferred_siblings, reason);
        }

        if (sl.res.finish_reasons.empty()) sl.res.finish_reasons.push_back(reason);
        else sl.res.finish_reasons[0] = reason;

        if (!sl.res.output_tokens.empty() && sl.res.output_tokens[0].size() > 1 && sl.first_token_emitted) {
            sl.res.decode_ms =
                std::chrono::duration<double, std::milli>(now - sl.t_decode_start).count();
            if (sl.res.decode_ms > 0.0) {
                sl.res.decode_tok_s =
                    static_cast<double>(sl.res.output_tokens[0].size() - 1) * 1000.0 / sl.res.decode_ms;
                sl.res.per_user_tok_s = sl.res.decode_tok_s;
            }
            if (sl.res.total_steps > 0) {
                sl.res.step_ms = sl.res.decode_ms / static_cast<double>(sl.res.total_steps);
                const int dec_toks = std::max(
                    0, static_cast<int>(sl.res.output_tokens[0].size()) - 1 - sl.res.jump_forward_tokens);
                if (dec_toks > 0) {
                    sl.res.mean_accept =
                        static_cast<double>(dec_toks) / static_cast<double>(sl.res.total_steps);
                }
            }
        }

        if (sl.report_request_finish) {
            eng.metrics_reg_.observe_e2e(std::chrono::duration<double>(now - sl.t_submit).count());
            eng.metrics_reg_.inc_request_finished(reason, 0);
        }

        if (eng.ctx_.cfg.enable_sliding_k) eng.sliding_k_.reset_slot(sl.slot_id);
        if (ngram_spec_active()) eng.ngram_drafter_.reset_slot(sl.slot_id);
        if (sl.lora_slot_id >= 0) {
            eng.lora_mgr_.release_adapter(sl.lora_slot_id, sl.lora_uid);
        }
        eng.kv_pool_.release_slot_blocks(sl.slot_id);
        auto prom = std::move(sl.promise);
        auto out  = std::move(sl.res);
        sl.reset(sl.slot_id);
        prom.set_value(std::move(out));
    }

    bool ngram_spec_active() const noexcept {
        return eng.ctx_.cfg.enable_ngram_spec &&
               eng.ctx_.cfg.ngram_spec_k > 0 &&
               !eng.ctx_.is_pp_enabled() &&
               !(eng.arch_->is_spec_loaded() && eng.ctx_.cfg.spec_k > 0);
    }

    int count_active_slots() const noexcept {
        int c = 0;
        for (const auto& sl : slots) {
            if (sl.state != SlotState::kFree) ++c;
        }
        return c;
    }

    bool has_active_decode_slots() const noexcept {
        for (const auto& sl : slots) {
            if (sl.state == SlotState::kDecode) return true;
        }
        return false;
    }

    // Attempt to trigger grammar Jump-Forward immediately after accepting a token on `sl`.
    // Returns true if Jump-Forward either finished the slot OR transitioned it to kPrefill continue!
    bool maybe_trigger_jump_forward(ActiveSlot& sl, bool& bt_dirty) {
        if (!sl.has_grammar || sl.vocab_index == nullptr || eng.tokenizer_ == nullptr) return false;
        if (sl.matcher.can_terminate() || sl.matcher.is_terminated()) return false;

        const std::string jf_bytes = sl.matcher.compute_jump_forward_bytes(128);
        if (jf_bytes.empty()) return false;

        const std::vector<int32_t> jf_toks =
            eng.tokenizer_->encode(jf_bytes, /*add_bos=*/false, /*add_eos=*/false, /*allow_special=*/false);
        if (jf_toks.empty()) return false;

        const int rem_gen = sl.max_new_tokens - static_cast<int>(sl.res.output_tokens[0].size());
        const int rem_seq = (eng.ctx_.cfg.max_seq_len - 1) - (sl.cur_seq_len + 1);
        const int max_m   = std::min({static_cast<int>(jf_toks.size()), rem_gen, rem_seq});
        if (max_m <= 0) return false;

        // Verify every jump-forward token cleanly advances GrammarMatcher using O(1) COW checkpoints!
        const auto whole_cp = sl.matcher.checkpoint();
        std::vector<int32_t> verified;
        verified.reserve(static_cast<size_t>(max_m));
        for (int i = 0; i < max_m; ++i) {
            const int32_t jt = jf_toks[static_cast<size_t>(i)];
            if (jt < 0 || jt >= eng.ctx_.manifest.vocab_size) break;
            if (is_stop_tok(jt, eng.ctx_.manifest, sl.sampling, sl.stop_on_eos)) break;
            const auto step_cp = sl.matcher.checkpoint();
            if (!sl.matcher.advance_token(*sl.vocab_index, jt)) {
                sl.matcher.restore(step_cp);
                break;
            }
            verified.push_back(jt);
        }
        if (verified.empty()) {
            sl.matcher.restore(whole_cp);
            return false;
        }

        const int M     = static_cast<int>(verified.size());
        const int new_p = sl.cur_seq_len + 1 + M;
        const int alloc_target = std::min(eng.ctx_.cfg.max_seq_len, new_p + 2);
        const int before_blks  = eng.kv_pool_.slot_mapped_blocks(sl.slot_id);
        if (!eng.ensure_req_kv_capacity(sl.slot_id, alloc_target, sl.hit_entry_idx)) {
            // Insufficient free KV for jump-forward burst: roll back matcher cleanly and decode normally!
            sl.matcher.restore(whole_cp);
            return false;
        }
        if (eng.kv_pool_.slot_mapped_blocks(sl.slot_id) != before_blks) bt_dirty = true;

        // Emit verified forced tokens directly to user & telemetry!
        if (sl.sampling.logprobs && sl.res.output_logprobs.empty()) {
            sl.res.output_logprobs.resize(1);
        }
        if (sl.sampling.has_penalties()) {
            eng.commit_tokens_to_penalties(sl.slot_id, verified);
        }
        if (ngram_spec_active()) {
            eng.ngram_drafter_.append_tokens(sl.slot_id, verified.data(), M);
        }

        for (int i = 0; i < M; ++i) {
            const int32_t jt = verified[static_cast<size_t>(i)];
            sl.res.output_tokens[0].push_back(jt);
            sl.res.total_tokens        += 1;
            sl.res.jump_forward_tokens += 1;
            total_gen_tokens.fetch_add(1, std::memory_order_relaxed);
            eng.metrics_reg_.add_generated_tokens(1);

            const TokenLogprobInfo* lp_ptr = nullptr;
            if (sl.sampling.logprobs) {
                TokenLogprobInfo forced_lp;
                forced_lp.token_id = jt;
                forced_lp.logprob  = 0.0f; // deterministic probability 1.0 -> logprob 0.0
                sl.res.output_logprobs[0].push_back(std::move(forced_lp));
                lp_ptr = &sl.res.output_logprobs[0].back();
            }
            if (!emit_token_cb(sl, jt, lp_ptr)) {
                finish_slot(sl, FinishReason::kAborted);
                return true;
            }
            if (static_cast<int>(sl.res.output_tokens[0].size()) >= sl.max_new_tokens ||
                (sl.cur_seq_len + 1 + i + 1) >= eng.ctx_.cfg.max_seq_len - 1) {
                finish_slot(sl, FinishReason::kLength);
                return true;
            }
        }

        // Queue [next_anchor, verified[0..M-1]] to be fed via prefill-continue chunk on the next step!
        sl.jf_feed_tokens.clear();
        sl.jf_feed_tokens.reserve(static_cast<size_t>(1 + M));
        sl.jf_feed_tokens.push_back(sl.next_anchor);
        sl.jf_feed_tokens.insert(sl.jf_feed_tokens.end(), verified.begin(), verified.end());
        sl.jf_feed_base_pos   = sl.cur_seq_len;
        sl.jf_feed_pos        = 0;
        sl.is_jf_continue     = true;
        sl.drafts_ready       = false;
        sl.num_pending_drafts = 0;
        sl.state              = SlotState::kPrefill;
        return true;
    }

    // Preempt the lowest-priority (tie-broken by most recently admitted) OTHER active slot
    // to free KV blocks for `requester_slot`. Returns victim slot_id >= 0, or -1 if none.
    int preempt_victim_for(int requester_slot, bool& bt_dirty) {
        std::vector<scheduler_policy::ActiveSlotMeta> metas;
        metas.reserve(slots.size());
        for (const auto& s : slots) {
            if (s.state == SlotState::kFree) continue;
            scheduler_policy::ActiveSlotMeta m;
            m.slot_id   = s.slot_id;
            m.priority  = s.priority;
            m.is_decode = (s.state == SlotState::kDecode);
            m.admit_seq = s.admit_seq;
            metas.push_back(m);
        }
        const int victim_id = scheduler_policy::select_preemption_victim(metas, requester_slot);
        if (victim_id < 0) return -1;

        auto& v = slots[static_cast<size_t>(victim_id)];

        // Synchronize all ranks before snapshotting/releasing victim KV blocks & resetting state!
        eng.ctx_.parallel_for_ranks([&](int rank) {
            if (eng.ctx_.main_streams[rank]) (void)hipStreamSynchronize(eng.ctx_.main_streams[rank]);
            if (eng.ctx_.track_a_streams_ready && eng.ctx_.main_dec_streams[rank]) {
                (void)hipStreamSynchronize(eng.ctx_.main_dec_streams[rank]);
            }
        });

        // Build full recompute token sequence [orig_prompt || already_generated] BEFORE freeing!
        static const std::vector<int32_t> kEmptyToks;
        const std::vector<int32_t>& gen_toks =
            (!v.res.output_tokens.empty()) ? v.res.output_tokens[0] : kEmptyToks;
        std::vector<int32_t> recompute = scheduler_policy::build_preemption_recompute_tokens(
            v.orig_prompt, gen_toks, eng.ctx_.cfg.max_seq_len);

        // Optional non-blocking offload of victim's full KV blocks to /dev/shm ARC (non-recurrent models!)
        const auto& caps = eng.arch_->capabilities();
        if (eng.shm_arc_.enabled() && !caps.supports_recurrent_state) {
            const int bs = eng.kv_pool_.block_size();
            const int computed_len = (v.state == SlotState::kDecode)
                ? v.cur_seq_len
                : (v.is_jf_continue ? (v.jf_feed_base_pos + v.jf_feed_pos) : v.prefill_pos);
            const int n_full = std::min(computed_len, static_cast<int>(recompute.size())) / bs;
            uint64_t chain_h = 0ULL;
            std::vector<void*> raw_ptrs;
            std::vector<const void*> c_ptrs;
            std::vector<size_t> sizes;
            for (int lb = 0; lb < n_full; ++lb) {
                const int32_t pb = eng.kv_pool_.block_at(v.slot_id, lb);
                if (pb < 0) break;
                const Digest256 btag = resolve_block_mm_tag(v.mm, (lb + 1) * bs);
                chain_h = RadixPrefixCache::compute_block_chain_hash(
                    chain_h, recompute.data() + lb * bs, bs, btag, v.lora_uid);
                if (eng.shm_arc_.contains(chain_h, &btag)) continue;
                eng.arch_->get_block_offload_slices(0, pb, raw_ptrs, sizes);
                if (raw_ptrs.empty() || raw_ptrs.size() != sizes.size()) continue;
                c_ptrs.assign(raw_ptrs.begin(), raw_ptrs.end());
                uint64_t ticket = 0ULL;
                if (eng.shm_arc_.enqueue_store_from_gpu0(
                        chain_h, c_ptrs, sizes, eng.ctx_.main_streams[0], &ticket, &btag) &&
                    ticket > 0ULL) {
                    eng.kv_pool_.set_block_d2h_ticket(pb, ticket);
                }
            }
        }

        // Release victim's GPU KV blocks & reset its recurrent / spec state
        eng.kv_pool_.release_slot_blocks(v.slot_id);
        bt_dirty = true;
        eng.ctx_.parallel_for_ranks([&](int rank) {
            const hipStream_t st = eng.ctx_.main_streams[rank];
            eng.arch_->reset_req_recurrent_state_rank(eng.ctx_, rank, v.slot_id, st);
            (void)hipMemsetAsync(eng.arch_->committed_slot_dev(rank) + v.slot_id,
                                 0, sizeof(int32_t), st);
        });
        if (eng.ctx_.cfg.enable_sliding_k) eng.sliding_k_.reset_slot(v.slot_id);
        if (ngram_spec_active()) eng.ngram_drafter_.reset_slot(v.slot_id);
        if (v.lora_slot_id >= 0) {
            eng.lora_mgr_.release_adapter(v.lora_slot_id, v.lora_uid);
        }

        // Keep multimodal metadata strictly aligned with recompute.size() across multiple preemptions!
        if (v.is_mm) {
            if (recompute.size() > v.mm.vis_map.size()) {
                const size_t old_len = v.mm.vis_map.size();
                v.mm.vis_map.resize(recompute.size(), -1);
                if (v.has_mrope) {
                    v.mm.mrope_pos_3d.reserve(recompute.size() * 3ULL);
                    for (size_t p = old_len; p < recompute.size(); ++p) {
                        const int64_t adj = static_cast<int64_t>(p) + v.rope_delta;
                        v.mm.mrope_pos_3d.push_back(adj);
                        v.mm.mrope_pos_3d.push_back(adj);
                        v.mm.mrope_pos_3d.push_back(adj);
                    }
                }
            } else if (recompute.size() < v.mm.vis_map.size()) {
                v.mm.vis_map.resize(recompute.size());
                if (v.has_mrope && v.mm.mrope_pos_3d.size() > recompute.size() * 3ULL) {
                    v.mm.mrope_pos_3d.resize(recompute.size() * 3ULL);
                }
            }
        }

        v.res.kv_preemptions += 1;
        eng.metrics_reg_.inc_kv_preemption();

        PendingJob pj;
        pj.req.prompt                 = std::move(recompute);
        pj.req.max_new_tokens         = v.max_new_tokens;
        pj.req.stop_on_eos            = v.stop_on_eos;
        pj.req.sys_anchor_len         = v.sys_anchor_len;
        pj.req.priority               = v.priority;
        pj.req.n                      = 1;
        pj.req.sampling               = std::move(v.sampling);
        pj.req.on_token               = std::move(v.on_token);
        pj.req.on_token_ex            = std::move(v.on_token_ex);
        pj.req.mm                     = std::move(v.mm);
        pj.req.lora_name              = std::move(v.lora_name);
        pj.req.grammar                = std::move(v.grammar);
        pj.req.vocab_index            = v.vocab_index;
        pj.promise                    = std::move(v.promise);
        pj.t_submit                   = v.t_submit;
        pj.submit_seq                 = 0ULL;
        pj.branch_idx                 = v.branch_idx;
        pj.is_preempted               = true;
        pj.count_prompt_tokens        = false; // already counted on initial admission
        pj.report_request_finish      = v.report_request_finish;
        pj.orig_prompt                = std::move(v.orig_prompt);
        pj.saved_seed                 = v.effective_seed;
        pj.saved_rng_step             = v.rng_step;
        pj.saved_first_token_emitted  = v.first_token_emitted;
        pj.saved_t_decode_start       = v.t_decode_start;
        pj.saved_res                  = std::move(v.res);
        pj.saved_matcher              = std::move(v.matcher);
        pj.deferred_siblings          = std::move(v.deferred_siblings);

        v.reset(victim_id);

        {
            std::lock_guard<std::mutex> lk(mu);
            waiting.push_front(std::move(pj));
        }
        return victim_id;
    }

    void admit_waiting_jobs(bool& bt_dirty) {
        const int K = eng.ctx_.cfg.spec_k;
        const auto& caps = eng.arch_->capabilities();

        while (true) {
            int free_slot = -1;
            for (int i = 0; i < static_cast<int>(slots.size()); ++i) {
                if (slots[static_cast<size_t>(i)].state == SlotState::kFree) {
                    free_slot = i;
                    break;
                }
            }
            if (free_slot < 0) break;

            PendingJob job;
            bool have_job = false;
            PrefixMatchResult pre_hit;
            double wait_sec = 0.0;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (waiting.empty()) break;

                const auto now = std::chrono::steady_clock::now();
                std::vector<scheduler_policy::WaitingJobMeta> metas;
                metas.reserve(waiting.size());
                for (const auto& wj : waiting) {
                    scheduler_policy::WaitingJobMeta m;
                    m.base_priority = wj.req.priority;
                    m.prompt_len    = wj.req.prompt.size();
                    m.wait_seconds  = std::chrono::duration<double>(now - wj.t_submit).count();
                    m.is_preempted  = wj.is_preempted;
                    m.submit_seq    = wj.submit_seq;
                    metas.push_back(m);
                }
                const size_t pick_idx = scheduler_policy::pick_next_waiting_index(metas);
                const auto& cand      = waiting[pick_idx];
                const auto& cand_req  = cand.req;
                const int P = std::max(1, std::min(static_cast<int>(cand_req.prompt.size()),
                                                   eng.ctx_.cfg.max_seq_len - 1));

                // Validate optional LoRA adapter BEFORE prefix-cache lookup so adapters NEVER alias prefixes!
                uint64_t cand_lora_uid = 0ULL;
                if (!cand_req.lora_name.empty()) {
                    cand_lora_uid = eng.lora_mgr_.adapter_uid(cand_req.lora_name);
                    if (cand_lora_uid == 0ULL) {
                        PendingJob bad = std::move(waiting[pick_idx]);
                        waiting.erase(waiting.begin() + static_cast<std::ptrdiff_t>(pick_idx));
                        cancel_pending_job(bad, FinishReason::kError);
                        continue;
                    }
                }

                // Peek PrefixCache WITHOUT modifying or evicting anything!
                // Skip prefix cache restore when full prompt_logprobs are still needed (initial prefill
                // or a request preempted before its first token was emitted).
                const bool skip_pc = cand_req.sampling.prompt_logprobs &&
                                     !(cand.is_preempted && cand.saved_first_token_emitted);
                if (!skip_pc && eng.prefix_cache_.capacity() > 0 && !cand_req.prompt.empty()) {
                    const std::vector<ImageHashSpan> empty_spans;
                    const auto& spans = (!cand_req.mm.empty()) ? cand_req.mm.image_spans : empty_spans;
                    const Digest256* fb_tag =
                        (!cand_req.mm.empty() && spans.empty() && !is_zero_digest256(cand_req.mm.mm_tag))
                            ? &cand_req.mm.mm_tag : nullptr;
                    pre_hit = eng.prefix_cache_.lookup(cand_req.prompt, spans, fb_tag, false, cand_lora_uid);
                }

                // Exact zero-thrash KV admission check BEFORE popping or evicting!
                const int shared_blks = static_cast<int>(pre_hit.full_blocks.size());
                const int min_need = std::max(
                    1, eng.kv_pool_.blocks_needed_for_len(
                           std::min(eng.ctx_.cfg.max_seq_len, P + 2 * (K + 1))) - shared_blks);
                const int evictable = eng.prefix_cache_.count_evictable_blocks(eng.kv_pool_, pre_hit.entry_idx);

                if (!eng.kv_pool_.can_admit(min_need, evictable)) {
                    if (count_active_slots() == 0) {
                        PendingJob bad = std::move(waiting[pick_idx]);
                        waiting.erase(waiting.begin() + static_cast<std::ptrdiff_t>(pick_idx));
                        cancel_pending_job(bad, FinishReason::kError);
                        continue;
                    }
                    // Active requests hold blocks: wait without evicting ANY prefix cache entry!
                    break;
                }

                wait_sec = metas[pick_idx].wait_seconds;
                job = std::move(waiting[pick_idx]);
                waiting.erase(waiting.begin() + static_cast<std::ptrdiff_t>(pick_idx));
                have_job = true;
            }
            if (!have_job) break;

            auto& sl = slots[static_cast<size_t>(free_slot)];
            sl.reset(free_slot);
            sl.state                 = SlotState::kPrefill;
            sl.priority              = job.req.priority;
            sl.branch_idx            = job.branch_idx;
            sl.admit_seq             = next_admit_seq++;
            sl.report_request_finish = job.report_request_finish;
            sl.t_submit              = job.t_submit;
            sl.prompt                = std::move(job.req.prompt);
            if (sl.prompt.empty()) {
                sl.prompt.push_back(eng.ctx_.manifest.bos_token_id >= 0 ? eng.ctx_.manifest.bos_token_id : 1);
            }
            if (static_cast<int>(sl.prompt.size()) >= eng.ctx_.cfg.max_seq_len) {
                sl.prompt.resize(static_cast<size_t>(eng.ctx_.cfg.max_seq_len - 1));
            }
            sl.orig_prompt    = job.is_preempted ? std::move(job.orig_prompt) : sl.prompt;
            sl.max_new_tokens = std::max(1, job.req.max_new_tokens);
            sl.stop_on_eos    = job.req.stop_on_eos;
            sl.sys_anchor_len = job.req.sys_anchor_len;
            sl.sampling       = std::move(job.req.sampling);
            sl.effective_seed = job.is_preempted
                ? job.saved_seed
                : (sl.sampling.has_seed ? sl.sampling.seed : next_sched_seed());
            sl.rng_step       = job.is_preempted ? job.saved_rng_step : 0ULL;
            sl.on_token       = std::move(job.req.on_token);
            sl.on_token_ex    = std::move(job.req.on_token_ex);
            sl.mm             = std::move(job.req.mm);
            sl.is_mm          = !sl.mm.empty();
            sl.has_mrope      = (sl.is_mm && caps.supports_mrope && !sl.mm.mrope_pos_3d.empty());
            sl.rope_delta     = sl.has_mrope ? sl.mm.mrope_delta : 0;
            sl.lora_name      = std::move(job.req.lora_name);
            sl.grammar        = std::move(job.req.grammar);
            sl.vocab_index    = job.req.vocab_index;
            sl.has_logit_bias = !sl.sampling.logit_bias.empty();
            sl.promise        = std::move(job.promise);
            sl.deferred_siblings = std::move(job.deferred_siblings);

            if (!sl.lora_name.empty()) {
                if (!eng.lora_mgr_.acquire_adapter(sl.lora_name, sl.lora_slot_id, sl.lora_uid)) {
                    finish_slot(sl, FinishReason::kError);
                    continue;
                }
            }

            if (job.is_preempted) {
                sl.is_resumed_preemption = true;
                sl.first_token_emitted   = job.saved_first_token_emitted;
                sl.t_decode_start        = job.saved_t_decode_start;
                sl.t_last_tok            = std::chrono::steady_clock::now();
                sl.res                   = std::move(job.saved_res);
                if (sl.res.output_tokens.empty()) sl.res.output_tokens.assign(1, {});
                if (sl.res.finish_reasons.empty()) sl.res.finish_reasons.assign(1, FinishReason::kRunning);
                else sl.res.finish_reasons[0] = FinishReason::kRunning;
                if (sl.grammar && sl.grammar->is_valid() && sl.vocab_index && sl.vocab_index->is_built()) {
                    sl.matcher     = job.saved_matcher.is_valid()
                        ? std::move(job.saved_matcher)
                        : grammar::GrammarMatcher(sl.grammar);
                    sl.has_grammar = sl.matcher.is_valid();
                }
            } else {
                sl.res.output_tokens.assign(1, {});
                sl.res.finish_reasons.assign(1, FinishReason::kRunning);
                if (sl.sampling.logprobs) {
                    sl.res.output_logprobs.assign(1, {});
                }
                if (sl.sampling.prompt_logprobs) {
                    sl.res.prompt_token_logprobs.resize(sl.prompt.size());
                    sl.res.prompt_token_logprobs[0].token_id = sl.prompt[0];
                    sl.res.prompt_token_logprobs[0].logprob  = 0.0f;
                }
                if (sl.grammar && sl.grammar->is_valid() && sl.vocab_index && sl.vocab_index->is_built()) {
                    sl.matcher     = grammar::GrammarMatcher(sl.grammar);
                    sl.has_grammar = sl.matcher.is_valid();
                }
                eng.metrics_reg_.observe_queue_wait(wait_sec);
            }

            // Validate multimodal metadata bounds BEFORE any GPU H2D copy (prevents VRAM overflow / host OOB!)
            if (sl.is_mm) {
                const size_t hdim = static_cast<size_t>(std::max(1, eng.ctx_.manifest.hidden_size));
                const size_t max_vis_rows = static_cast<size_t>(eng.ctx_.arena[0].max_toks) + 1ULL;
                const size_t n_vis_rows = sl.mm.visual_embeds_bf16.size() / hdim;
                bool mm_ok = (sl.mm.visual_embeds_bf16.size() % hdim == 0) &&
                             (n_vis_rows <= max_vis_rows) &&
                             (sl.mm.vis_map.size() == sl.prompt.size()) &&
                             (!sl.has_mrope || sl.mm.mrope_pos_3d.size() == sl.prompt.size() * 3ULL);
                if (mm_ok) {
                    for (int32_t vi : sl.mm.vis_map) {
                        if (vi < -1 || (vi >= 0 && static_cast<size_t>(vi) >= n_vis_rows)) {
                            mm_ok = false;
                            break;
                        }
                    }
                }
                if (!mm_ok) {
                    finish_slot(sl, FinishReason::kError);
                    continue;
                }
            }

            const int P = static_cast<int>(sl.prompt.size());
            if (job.count_prompt_tokens) {
                total_prompt_tokens.fetch_add(static_cast<uint64_t>(P), std::memory_order_relaxed);
                eng.metrics_reg_.add_prompt_tokens(static_cast<uint64_t>(P));
            }

            eng.ctx_.parallel_for_ranks([&](int rank) {
                const hipStream_t st = eng.ctx_.main_streams[rank];
                eng.arch_->reset_req_recurrent_state_rank(eng.ctx_, rank, free_slot, st);
                (void)hipMemsetAsync(eng.arch_->committed_slot_dev(rank) + free_slot,
                                     0, sizeof(int32_t), st);
            });

            if (pre_hit.entry_idx >= 0) {
                if (eng.restore_prefix_entry(free_slot, pre_hit, pre_hit.entry_idx)) {
                    sl.hit_entry_idx = pre_hit.entry_idx;
                    sl.prefill_pos   = pre_hit.replay_start;
                    sl.res.prefix_cache_hit_tokens += pre_hit.effective_hit_toks;
                    if (pre_hit.effective_hit_toks > 0) {
                        gpu_prefix_hits.fetch_add(
                            static_cast<uint64_t>(pre_hit.effective_hit_toks),
                            std::memory_order_relaxed);
                        eng.metrics_reg_.add_prefix_cache_hits(
                            static_cast<uint64_t>(pre_hit.effective_hit_toks), 0);
                    }
                } else {
                    sl.hit_entry_idx = -1;
                    sl.prefill_pos   = 0;
                }
            }

            const int init_alloc = std::min(
                eng.ctx_.cfg.max_seq_len,
                P + std::min(sl.max_new_tokens + 2 * (K + 1), 1024));
            if (!eng.ensure_req_kv_capacity(free_slot, init_alloc, sl.hit_entry_idx)) {
                finish_slot(sl, FinishReason::kError);
                continue;
            }
            bt_dirty = true;

            // Optional /dev/shm ARC restore for non-recurrent models (e.g. DSV4.1) on GPU miss/preemption resume!
            if (eng.shm_arc_.enabled() && !caps.supports_recurrent_state &&
                !(sl.sampling.prompt_logprobs && !sl.first_token_emitted)) {
                const int bs         = eng.kv_pool_.block_size();
                const int swa_tail   = caps.swa_replay_tokens;
                const int max_blks   = (P > swa_tail + 1) ? ((P - 1 - swa_tail) / bs) : 0;
                const int start_blk  = sl.prefill_pos / bs;
                if (max_blks > start_blk) {
                    uint64_t chain_h = 0ULL;
                    for (int lb = 0; lb < start_blk; ++lb) {
                        const Digest256 btag = resolve_block_mm_tag(sl.mm, (lb + 1) * bs);
                        chain_h = RadixPrefixCache::compute_block_chain_hash(
                            chain_h, sl.prompt.data() + lb * bs, bs, btag, sl.lora_uid);
                    }
                    int arc_hit_blks = 0;
                    for (int lb = start_blk; lb < max_blks; ++lb) {
                        const Digest256 btag = resolve_block_mm_tag(sl.mm, (lb + 1) * bs);
                        chain_h = RadixPrefixCache::compute_block_chain_hash(
                            chain_h, sl.prompt.data() + lb * bs, bs, btag, sl.lora_uid);
                        const int64_t cpu_blk = eng.shm_arc_.lookup_and_pin(chain_h, &btag);
                        if (cpu_blk < 0) break;
                        const int32_t pb = eng.kv_pool_.block_at(free_slot, lb);
                        if (pb < 0) {
                            eng.shm_arc_.unpin(cpu_blk);
                            break;
                        }
                        std::atomic<bool> load_ok{true};
                        eng.ctx_.parallel_for_ranks([&](int rank) {
                            std::vector<void*> ptrs;
                            std::vector<size_t> sizes;
                            eng.arch_->get_block_offload_slices(rank, pb, ptrs, sizes);
                            if (ptrs.empty()) return;
                            const int dev = eng.ctx_.cfg.device_ids[static_cast<size_t>(rank)];
                            if (!eng.shm_arc_.load_block_to_gpu(
                                    dev, cpu_blk, ptrs, sizes, eng.ctx_.main_streams[rank])) {
                                load_ok.store(false, std::memory_order_relaxed);
                            }
                            (void)hipStreamSynchronize(eng.ctx_.main_streams[rank]);
                        });
                        eng.shm_arc_.unpin(cpu_blk);
                        if (!load_ok.load(std::memory_order_acquire)) break;
                        ++arc_hit_blks;
                    }
                    if (arc_hit_blks > 0) {
                        const int arc_toks = arc_hit_blks * bs;
                        sl.prefill_pos = (start_blk + arc_hit_blks) * bs;
                        sl.res.cpu_arc_hit_tokens += arc_toks;
                        cpu_prefix_hits.fetch_add(static_cast<uint64_t>(arc_toks), std::memory_order_relaxed);
                        eng.metrics_reg_.add_prefix_cache_hits(0, static_cast<uint64_t>(arc_toks));
                    }
                }
            }

            sl.ckpts = sl.is_resumed_preemption
                ? std::vector<int>{}
                : eng.prefix_cache_.compute_checkpoint_lengths(P, sl.sys_anchor_len);
            sl.ckpt_idx = 0;

            // Upload permanent req_slot sampling metadata, penalty tables, logit_bias & bitmask on root!
            eng.reset_slot_penalties(free_slot);
            if (sl.sampling.has_penalties()) {
                eng.populate_prompt_seen_bits(free_slot, sl.orig_prompt);
                if (sl.is_resumed_preemption && !sl.res.output_tokens.empty() && !sl.res.output_tokens[0].empty()) {
                    eng.commit_tokens_to_penalties(free_slot, sl.res.output_tokens[0]);
                }
            }
            eng.upload_slot_sampling_desc(free_slot, sl.sampling, sl.effective_seed, sl.rng_step);
            eng.upload_slot_logit_bias(free_slot, sl.sampling.logit_bias);
            eng.reset_slot_bitmask(free_slot, /*use_dec_stream=*/false);

            // Reset / seed Adaptive Sliding-K & Prompt Lookup N-gram drafter for this slot
            if (eng.ctx_.cfg.enable_sliding_k) {
                eng.sliding_k_.reset_slot(free_slot);
                eng.sliding_k_.set_slot_context(
                    free_slot, sl.sampling.temperature, P, sl.has_grammar ? 0 : -1);
            }
            if (ngram_spec_active()) {
                eng.ngram_drafter_.ingest_prompt(free_slot, sl.prompt.data(), P);
            }
        }
    }

    // Run 1 chunk of prefill (or Jump-Forward continue chunk) for one slot
    void step_one_prefill(bool& bt_dirty) {
        std::vector<int> pf_slots;
        std::vector<int> mm_slots;
        for (int i = 0; i < static_cast<int>(slots.size()); ++i) {
            if (slots[static_cast<size_t>(i)].state == SlotState::kPrefill) {
                pf_slots.push_back(i);
                if (slots[static_cast<size_t>(i)].is_mm && !slots[static_cast<size_t>(i)].is_jf_continue) {
                    mm_slots.push_back(i);
                }
            }
        }
        if (pf_slots.empty()) return;

        int chosen = pf_slots[0];
        if (!mm_slots.empty()) {
            chosen = mm_slots[static_cast<size_t>(mm_rr_cursor % static_cast<int>(mm_slots.size()))];
            mm_rr_cursor = (mm_rr_cursor + 1) & 0x7FFFFFFF;
        }

        auto& sl = slots[static_cast<size_t>(chosen)];
        if (bt_dirty) {
            eng.upload_block_tables();
            bt_dirty = false;
        }

        const int root   = eng.ctx_.last_stage_root();
        const int last_s = eng.ctx_.pp_size - 1;
        const int K      = eng.ctx_.cfg.spec_k;
        const auto& caps = eng.arch_->capabilities();
        const int state_dim  = (caps.mtp_state_dim > 0) ? caps.mtp_state_dim : eng.ctx_.manifest.hidden_size;
        const int vocab_size = eng.ctx_.manifest.vocab_size;

        const bool is_jf          = sl.is_jf_continue;
        const bool want_prompt_lp = sl.sampling.prompt_logprobs && !is_jf && !sl.first_token_emitted;
        const bool any_decoding   = has_active_decode_slots();

        int eff_chunk_size = eng.ctx_.cfg.prefill_chunk_size;
        if (any_decoding && eng.ctx_.cfg.adaptive_prefill_chunk) {
            // Sarathi dimensionless TBT-calibrated token budget (0 overhead when !any_decoding!)
            std::vector<ActiveDecodeSlotInfo> d_infos;
            for (const auto& s : slots) {
                if (s.state == SlotState::kDecode) {
                    d_infos.push_back(ActiveDecodeSlotInfo{
                        s.slot_id, s.cur_seq_len,
                        (s.drafts_ready ? (s.num_pending_drafts + 1) : 1), s.priority
                    });
                }
            }
            ActivePrefillSlotInfo p_info{};
            p_info.slot_id = sl.slot_id;
            p_info.prefill_pos = is_jf ? (sl.jf_feed_base_pos + sl.jf_feed_pos) : sl.prefill_pos;
            p_info.remaining_prompt_toks = is_jf
                ? (static_cast<int>(sl.jf_feed_tokens.size()) - sl.jf_feed_pos)
                : (static_cast<int>(sl.prompt.size()) - sl.prefill_pos);
            p_info.next_prefix_ckpt = (!is_jf && !sl.is_resumed_preemption && sl.ckpt_idx < sl.ckpts.size())
                ? sl.ckpts[sl.ckpt_idx] : -1;
            p_info.priority       = sl.priority;
            p_info.is_mm          = (!is_jf && sl.is_mm);
            p_info.want_prompt_lp = want_prompt_lp;
            p_info.is_jf_continue = is_jf;

            MixedBatchRuntimeCaps rcaps{};
            rcaps.supports_recurrent_state = caps.supports_recurrent_state;
            rcaps.is_pp_enabled            = eng.ctx_.is_pp_enabled();
            rcaps.decode_hipgraph_active   = eng.ctx_.cfg.enable_hipgraph;
            rcaps.max_dec_toks             = eng.ctx_.arena[root].max_dec_toks;

            const MixedStepPlan mplan = eng.mixed_planner_.plan(
                d_infos.data(), static_cast<int>(d_infos.size()), &p_info, 1, rcaps);
            if (mplan.prefill_chunk_len > 0) {
                eff_chunk_size = mplan.prefill_chunk_len;
            }
        } else {
            eff_chunk_size = scheduler_policy::compute_adaptive_prefill_chunk(
                eng.ctx_.cfg.prefill_chunk_size, eng.ctx_.cfg.adaptive_prefill_chunk, any_decoding);
        }
        if (want_prompt_lp) {
            // Cap <= min(511, max_dec_toks - 1) so full_logits_f32 fits all chunk rows + 1 backup row
            // AND DSV4.1 never triggers DecoderReplay L20 trimming (T > 768)!
            const int max_lp_chunk = std::min(511, std::max(1, eng.ctx_.arena[root].max_dec_toks - 1));
            eff_chunk_size = std::min(eff_chunk_size, max_lp_chunk);
        }

        const int32_t* src_toks_ptr = nullptr;
        int src_off       = 0;
        int kv_start_pos  = 0;
        int clen          = 0;
        int chunk_end_kv  = 0;
        bool is_last      = false;
        bool save_after   = false;
        bool is_sys       = false;

        if (is_jf) {
            const int total_jf = static_cast<int>(sl.jf_feed_tokens.size());
            const int end_jf   = std::min(total_jf, sl.jf_feed_pos + eff_chunk_size);
            src_toks_ptr       = sl.jf_feed_tokens.data() + sl.jf_feed_pos;
            src_off            = sl.jf_feed_pos;
            kv_start_pos       = sl.jf_feed_base_pos + sl.jf_feed_pos;
            clen               = end_jf - sl.jf_feed_pos;
            chunk_end_kv       = sl.jf_feed_base_pos + end_jf;
            is_last            = (end_jf == total_jf);
        } else {
            const int P = static_cast<int>(sl.prompt.size());
            while (sl.ckpt_idx < sl.ckpts.size() && sl.ckpts[sl.ckpt_idx] <= sl.prefill_pos) {
                ++sl.ckpt_idx;
            }
            int chunk_end = std::min(P, sl.prefill_pos + eff_chunk_size);
            if (!sl.is_resumed_preemption &&
                sl.ckpt_idx < sl.ckpts.size() && sl.ckpts[sl.ckpt_idx] <= chunk_end) {
                chunk_end  = sl.ckpts[sl.ckpt_idx++];
                save_after = true;
                is_sys     = (sl.sys_anchor_len > 0 && chunk_end <= sl.sys_anchor_len);
            }
            src_toks_ptr = sl.prompt.data() + sl.prefill_pos;
            src_off      = sl.prefill_pos;
            kv_start_pos = sl.prefill_pos;
            clen         = chunk_end - sl.prefill_pos;
            chunk_end_kv = chunk_end;
            is_last      = (chunk_end == P);
        }

        const bool need_full_logits = sl.needs_full_logits();
        const bool do_mtp    = (!is_jf && K > 0 &&
                                caps.spec_mode == SpecMode::kMtp && eng.arch_->is_spec_loaded());
        const bool do_dspark = (!is_jf && K > 0 &&
                                caps.spec_mode == SpecMode::kDspark && eng.arch_->is_spec_loaded());
        if (is_last) sl.cur_seq_len = chunk_end_kv;

        // Upload live grammar bitmask right before final chunk predicts next token!
        if (is_last && sl.has_grammar && sl.vocab_index != nullptr) {
            eng.update_slot_bitmask(sl.slot_id, sl.matcher, *sl.vocab_index, /*use_dec_stream=*/false);
        }

        std::vector<int64_t> h_pos(static_cast<size_t>(clen));
        std::vector<int64_t> h_kv(static_cast<size_t>(clen));
        std::vector<int32_t> h_treq(static_cast<size_t>(clen), sl.slot_id);
        std::vector<int64_t> h_deltas;
        if (is_jf && sl.has_mrope) {
            h_deltas.assign(static_cast<size_t>(clen), sl.rope_delta);
        }
        int32_t h_qsl[2] = {0, clen};
        for (int i = 0; i < clen; ++i) {
            h_pos[static_cast<size_t>(i)] = static_cast<int64_t>(kv_start_pos + i);
            h_kv[static_cast<size_t>(i)]  = eng.kv_pool_.phys_kv_slot(sl.slot_id, kv_start_pos + i);
        }

        const int     pf_mode    = (kv_start_pos == 0) ? 1 : 2;
        // Exact match with gdp.hip / gdn.hip: dst_slot = (pf_mode == 1) ? 0 : ((base_slot == 0) ? 1 : 0)!
        const int32_t next_cslot = (pf_mode == 1) ? 0 : ((sl.committed_slot == 0) ? 1 : 0);
        const int64_t bridge_pos = static_cast<int64_t>(kv_start_pos - 1);
        const int64_t bridge_kv  = (kv_start_pos > 0) ? eng.kv_pool_.phys_kv_slot(sl.slot_id, kv_start_pos - 1) : -1;

        const bool use_mm_chunk    = (!is_jf && sl.is_mm);
        const bool use_mrope_chunk = (!is_jf && sl.has_mrope);
        const bool use_delta_chunk = (is_jf && sl.has_mrope);
        const bool use_lora_chunk  = (sl.lora_slot_id >= 0);
        std::vector<int32_t> h_lora_slots;
        if (use_lora_chunk) {
            h_lora_slots.assign(static_cast<size_t>(clen), sl.lora_slot_id);
        }
        const int  top_k_lp        = std::clamp(sl.sampling.top_logprobs, 0, GpuContext::max_top_logprobs);
        const int  n_prompt_rows   = want_prompt_lp ? (is_last ? (clen - 1) : clen) : 0;

        auto upload_pf_meta = [&](int rank) {
            auto& ar = eng.ctx_.arena[rank];
            const hipStream_t st = eng.ctx_.main_streams[rank];
            (void)hipMemcpyAsync(ar.step_input_ids, src_toks_ptr,
                                 static_cast<size_t>(clen) * sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(ar.step_positions, h_pos.data(),
                                 static_cast<size_t>(clen) * sizeof(int64_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(ar.step_kv_slots, h_kv.data(),
                                 static_cast<size_t>(clen) * sizeof(int64_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(ar.step_tok_req_slot, h_treq.data(),
                                 static_cast<size_t>(clen) * sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(ar.step_req_slots, &sl.slot_id, sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(ar.step_q_start_loc, h_qsl, 2 * sizeof(int32_t), hipMemcpyHostToDevice, st);
            if (use_mm_chunk) {
                (void)hipMemcpyAsync(ar.vis_embeds, sl.mm.visual_embeds_bf16.data(),
                                     sl.mm.visual_embeds_bf16.size() * sizeof(uint16_t),
                                     hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(ar.vis_map, sl.mm.vis_map.data() + src_off,
                                     static_cast<size_t>(clen) * sizeof(int32_t), hipMemcpyHostToDevice, st);
                if (use_mrope_chunk) {
                    (void)hipMemcpyAsync(ar.step_mrope_pos_3d,
                                         sl.mm.mrope_pos_3d.data() + static_cast<size_t>(src_off) * 3ULL,
                                         static_cast<size_t>(clen) * 3ULL * sizeof(int64_t),
                                         hipMemcpyHostToDevice, st);
                }
            } else if (use_delta_chunk) {
                (void)hipMemcpyAsync(ar.step_rope_delta_dev, h_deltas.data(),
                                     static_cast<size_t>(clen) * sizeof(int64_t), hipMemcpyHostToDevice, st);
            }
            if (use_lora_chunk) {
                eng.lora_mgr_.upload_step_token_slots(rank, h_lora_slots.data(), clen, st);
            }
        };

        auto run_pf_last_stage_tail = [&](int rank) {
            auto& ar = eng.ctx_.arena[rank];
            const hipStream_t st = eng.ctx_.main_streams[rank];
            const bool is_root   = (rank == root);

            const bool run_full_tail = want_prompt_lp || (is_last && need_full_logits);
            if (run_full_tail) {
                const int gather_rows = want_prompt_lp ? clen : 1;
                sybila_xgmi_barrier(&eng.ctx_.xgmi_peers[rank], st);
                if (is_root) {
                    sybila_gather_logits_f32(&eng.ctx_.logits_peers, ar.full_logits_f32, gather_rows, st);

                    // 1. Prompt token logprobs for prompt positions [src_off + 1 .. src_off + n_prompt_rows]
                    if (want_prompt_lp && n_prompt_rows > 0 &&
                        ar.logprob_chosen_ids_dev != nullptr && ar.chosen_logprobs_dev != nullptr) {
                        (void)hipMemcpyAsync(ar.logprob_chosen_ids_dev,
                                             sl.prompt.data() + src_off + 1,
                                             static_cast<size_t>(n_prompt_rows) * sizeof(int32_t),
                                             hipMemcpyHostToDevice, st);
                        sybila_compute_token_logprobs(
                            ar.full_logits_f32,
                            ar.logprob_chosen_ids_dev,
                            ar.chosen_logprobs_dev,
                            (top_k_lp > 0) ? ar.top_logprob_ids_dev : nullptr,
                            (top_k_lp > 0) ? ar.top_logprob_vals_dev : nullptr,
                            n_prompt_rows,
                            vocab_size,
                            top_k_lp,
                            st);
                    }

                    // 2. Final token sampling (with bitmask / logit_bias / penalties / exact logprobs!)
                    if (is_last) {
                        const int tok0_row = want_prompt_lp ? (clen - 1) : 0;
                        float* tok0_logits =
                            ar.full_logits_f32 + static_cast<size_t>(tok0_row) * static_cast<size_t>(vocab_size);
                        if (sl.has_grammar || sl.has_logit_bias) {
                            sybila_apply_vocab_bitmask_and_bias(
                                tok0_logits,
                                sl.has_grammar ? ar.vocab_bitmask_dev : nullptr,
                                sl.has_grammar ? ar.bitmask_words : 0,
                                sl.has_logit_bias ? ar.logit_bias_ids_dev : nullptr,
                                sl.has_logit_bias ? ar.logit_bias_vals_dev : nullptr,
                                sl.has_logit_bias ? ar.logit_bias_counts_dev : nullptr,
                                GpuContext::max_logit_bias_per_req,
                                ar.step_req_slots, 1, 1, vocab_size, st);
                        }

                        // Preserve pre-softmax post-bitmask/bias logits before stochastic softmax overwrites in-place!
                        float* backup_logits = nullptr;
                        if (sl.sampling.logprobs && sl.sampling.is_stochastic()) {
                            const int backup_row = ar.max_dec_toks - 1;
                            backup_logits = ar.full_logits_f32 +
                                            static_cast<size_t>(backup_row) * static_cast<size_t>(vocab_size);
                            (void)hipMemcpyAsync(backup_logits, tok0_logits,
                                                 static_cast<size_t>(vocab_size) * sizeof(float),
                                                 hipMemcpyDeviceToDevice, st);
                        }

                        sybila_apply_penalties_and_filter_probs(
                            tok0_logits, ar.sampling_argmax,
                            ar.prompt_seen_bits, ar.gen_token_counts,
                            ar.sampling_descs, ar.step_req_slots,
                            nullptr, 0, 0, 0, 1, 1, vocab_size, st);
                        sybila_sample_and_record_tokens(
                            tok0_logits, ar.sampling_argmax,
                            ar.sampling_descs, ar.step_req_slots,
                            ar.pred_tokens, nullptr, 0, kMaxSpecK,
                            ar.gen_token_counts, 1u, 1, vocab_size, st);
                        sybila_advance_rng_steps(ar.sampling_descs, ar.step_req_slots, 1, st);

                        if (sl.sampling.logprobs && ar.chosen_logprobs_dev != nullptr) {
                            const int lp_off = n_prompt_rows; // 0 if !want_prompt_lp, clen-1 if want_prompt_lp
                            sybila_compute_token_logprobs(
                                backup_logits ? backup_logits : tok0_logits,
                                ar.pred_tokens,
                                ar.chosen_logprobs_dev + lp_off,
                                (top_k_lp > 0) ? (ar.top_logprob_ids_dev + static_cast<size_t>(lp_off) * static_cast<size_t>(top_k_lp)) : nullptr,
                                (top_k_lp > 0) ? (ar.top_logprob_vals_dev + static_cast<size_t>(lp_off) * static_cast<size_t>(top_k_lp)) : nullptr,
                                1, vocab_size, top_k_lp, st);
                        }
                    }
                }
                sybila_xgmi_barrier(&eng.ctx_.xgmi_peers[rank], st);
            }

            // Populate DSpark context KV (L40..42) and seed initial K parallel drafts on is_last!
            if (do_dspark) {
                if (is_last) {
                    (void)hipMemcpyAsync(eng.arch_->req_seq_lens_dev(rank) + sl.slot_id,
                                         &sl.cur_seq_len, sizeof(int32_t), hipMemcpyHostToDevice, st);
                }
                MtpForwardArgs dargs{};
                dargs.num_reqs                = 1;
                dargs.num_tokens              = clen;
                dargs.next_ids_dev            = is_last ? ar.pred_tokens : nullptr;
                dargs.h_in_dev                = eng.arch_->final_hidden_for_spec_dev(rank);
                dargs.positions_dev           = ar.step_positions;
                dargs.tok_req_slot_dev        = ar.step_tok_req_slot;
                dargs.max_ctx_len             = chunk_end_kv;
                dargs.preds_out_dev           = is_last ? ar.draft_tokens : nullptr;
                dargs.single_prefill_req_slot = sl.slot_id;
                dargs.output_full_logits      = (is_last && need_full_logits);
                dargs.select_mtp_k            = is_last ? K : 0;
                dargs.is_prefill              = true;
                eng.arch_->forward_mtp_rank(eng.ctx_, rank, dargs);
                if (is_last && need_full_logits && is_root) {
                    sybila_advance_rng_steps(ar.sampling_descs, ar.step_req_slots, 1, st);
                }
            }

            // Populate MTP KV & indexer caches for prompt positions [0 .. P-2] + save h[chunk_end - 1]!
            if (do_mtp) {
                const uint8_t* prev_h_s =
                    static_cast<const uint8_t*>(ar.prefill_prev_h) +
                    static_cast<size_t>(sl.slot_id) * static_cast<size_t>(state_dim) * sizeof(uint16_t);
                if (kv_start_pos > 0) {
                    (void)hipMemcpyAsync(ar.mtp_ext_ids, src_toks_ptr,
                                         sizeof(int32_t), hipMemcpyHostToDevice, st);
                    (void)hipMemcpyAsync(ar.mtp_ext_pos, &bridge_pos,
                                         sizeof(int64_t), hipMemcpyHostToDevice, st);
                    (void)hipMemcpyAsync(ar.mtp_ext_kv_slots, &bridge_kv,
                                         sizeof(int64_t), hipMemcpyHostToDevice, st);
                    if (use_mm_chunk) {
                        (void)hipMemcpyAsync(ar.vis_map, sl.mm.vis_map.data() + src_off,
                                             sizeof(int32_t), hipMemcpyHostToDevice, st);
                        if (use_mrope_chunk) {
                            (void)hipMemcpyAsync(ar.step_mrope_pos_3d,
                                                 sl.mm.mrope_pos_3d.data() + static_cast<size_t>(src_off - 1) * 3ULL,
                                                 3ULL * sizeof(int64_t), hipMemcpyHostToDevice, st);
                        }
                    }
                    MtpForwardArgs bargs{};
                    bargs.num_reqs                = 1;
                    bargs.num_tokens              = 1;
                    bargs.next_ids_dev            = ar.mtp_ext_ids;
                    bargs.h_in_dev                = prev_h_s;
                    bargs.positions_dev           = ar.mtp_ext_pos;
                    bargs.kv_slots_dev            = ar.mtp_ext_kv_slots;
                    bargs.tok_req_slot_dev        = ar.step_tok_req_slot;
                    bargs.max_ctx_len             = kv_start_pos;
                    bargs.h_out_dev               = nullptr;
                    bargs.preds_out_dev           = nullptr;
                    bargs.use_mm_embeds           = use_mm_chunk;
                    bargs.use_mrope               = use_mrope_chunk;
                    bargs.use_rope_delta          = false;
                    bargs.single_prefill_req_slot = sl.slot_id;
                    bargs.is_prefill              = true;
                    eng.arch_->forward_mtp_rank(eng.ctx_, rank, bargs);
                }
                if (clen > 1) {
                    const int mtp_cnt = clen - 1;
                    (void)hipMemcpyAsync(ar.mtp_ext_ids, src_toks_ptr + 1,
                                         static_cast<size_t>(mtp_cnt) * sizeof(int32_t),
                                         hipMemcpyHostToDevice, st);
                    if (use_mm_chunk) {
                        (void)hipMemcpyAsync(ar.vis_map, sl.mm.vis_map.data() + src_off + 1,
                                             static_cast<size_t>(mtp_cnt) * sizeof(int32_t),
                                             hipMemcpyHostToDevice, st);
                        if (use_mrope_chunk && kv_start_pos > 0) {
                            (void)hipMemcpyAsync(ar.step_mrope_pos_3d,
                                                 sl.mm.mrope_pos_3d.data() + static_cast<size_t>(src_off) * 3ULL,
                                                 static_cast<size_t>(mtp_cnt) * 3ULL * sizeof(int64_t),
                                                 hipMemcpyHostToDevice, st);
                        }
                    }
                    MtpForwardArgs cargs{};
                    cargs.num_reqs                = 1;
                    cargs.num_tokens              = mtp_cnt;
                    cargs.next_ids_dev            = ar.mtp_ext_ids;
                    cargs.h_in_dev                = eng.arch_->final_hidden_for_spec_dev(rank);
                    cargs.positions_dev           = ar.step_positions;
                    cargs.kv_slots_dev            = ar.step_kv_slots;
                    cargs.tok_req_slot_dev        = ar.step_tok_req_slot;
                    cargs.max_ctx_len             = chunk_end_kv - 1;
                    cargs.h_out_dev               = nullptr;
                    cargs.preds_out_dev           = nullptr;
                    cargs.use_mm_embeds           = use_mm_chunk;
                    cargs.use_mrope               = use_mrope_chunk;
                    cargs.use_rope_delta          = false;
                    cargs.single_prefill_req_slot = sl.slot_id;
                    cargs.is_prefill              = true;
                    eng.arch_->forward_mtp_rank(eng.ctx_, rank, cargs);
                }
                const uint8_t* h_src =
                    static_cast<const uint8_t*>(eng.arch_->final_hidden_for_spec_dev(rank)) +
                    static_cast<size_t>(clen - 1) * static_cast<size_t>(state_dim) * sizeof(uint16_t);
                uint8_t* h_dst =
                    static_cast<uint8_t*>(ar.prefill_prev_h) +
                    static_cast<size_t>(sl.slot_id) * static_cast<size_t>(state_dim) * sizeof(uint16_t);
                (void)hipMemcpyAsync(h_dst, h_src,
                                     static_cast<size_t>(state_dim) * sizeof(uint16_t),
                                     hipMemcpyDeviceToDevice, st);
            }
        };

        if (eng.arch_->needs_host_step_prep()) {
            eng.arch_->prepare_host_step(eng.ctx_, src_toks_ptr,
                                         h_pos.data(), h_treq.data(), clen, /*use_dec_streams=*/false);
        }

        const bool run_lm_this_chunk = want_prompt_lp || is_last;
        const int  lm_tok_off        = want_prompt_lp ? 0 : (is_last ? (clen - 1) : 0);
        const int  lm_tok_cnt        = want_prompt_lp ? clen : (is_last ? 1 : 0);
        const bool lm_full_logits    = want_prompt_lp || (is_last && need_full_logits);

        if (!eng.ctx_.is_pp_enabled()) {
            eng.ctx_.parallel_for_ranks([&](int rank) {
                const hipStream_t st = eng.ctx_.main_streams[rank];
                upload_pf_meta(rank);

                TargetForwardArgs targs{};
                targs.num_reqs                = 1;
                targs.num_tokens              = clen;
                targs.qlen_uniform            = 0;
                targs.max_ctx_len             = chunk_end_kv;
                targs.prefill_mode            = pf_mode;
                targs.capture_h_for_spec      = (do_mtp || do_dspark);
                targs.run_lm_head             = run_lm_this_chunk;
                targs.lm_head_tok_offset      = lm_tok_off;
                targs.lm_head_num_toks        = lm_tok_cnt;
                targs.use_mm_embeds           = use_mm_chunk;
                targs.use_mrope               = use_mrope_chunk;
                targs.use_rope_delta          = use_delta_chunk;
                targs.single_prefill_req_slot = sl.slot_id;
                targs.output_full_logits      = lm_full_logits;
                targs.graph_capture_mode      = false;
                targs.pp_stage                = 0;
                LoraRuntimeView lora_view{};
                if (use_lora_chunk) lora_view = eng.lora_mgr_.runtime_view_for_rank(rank, true);
                targs.lora                    = lora_view.active ? &lora_view : nullptr;
                eng.arch_->forward_target_rank(eng.ctx_, rank, targs);

                run_pf_last_stage_tail(rank);

                (void)hipMemcpyAsync(eng.arch_->committed_slot_dev(rank) + sl.slot_id,
                                     &next_cslot, sizeof(int32_t), hipMemcpyHostToDevice, st);
            });
        } else {
            eng.ctx_.parallel_for_ranks(upload_pf_meta);
            for (int s = 0; s < eng.ctx_.pp_size; ++s) {
                const bool is_last_st = (s == last_s);
                eng.ctx_.parallel_for_stage(s, [&](int rank) {
                    auto& ar = eng.ctx_.arena[rank];
                    const hipStream_t st = eng.ctx_.main_streams[rank];
                    TargetForwardArgs targs{};
                    targs.num_reqs                = 1;
                    targs.num_tokens              = clen;
                    targs.qlen_uniform            = 0;
                    targs.max_ctx_len             = chunk_end_kv;
                    targs.prefill_mode            = pf_mode;
                    targs.capture_h_for_spec      = ((do_mtp || do_dspark) && is_last_st);
                    targs.run_lm_head             = (run_lm_this_chunk && is_last_st);
                    targs.lm_head_tok_offset      = (run_lm_this_chunk && is_last_st) ? lm_tok_off : 0;
                    targs.lm_head_num_toks        = (run_lm_this_chunk && is_last_st) ? lm_tok_cnt : 0;
                    targs.use_mm_embeds           = use_mm_chunk;
                    targs.use_mrope               = use_mrope_chunk;
                    targs.use_rope_delta          = use_delta_chunk;
                    targs.single_prefill_req_slot = sl.slot_id;
                    targs.output_full_logits      = (lm_full_logits && is_last_st);
                    targs.graph_capture_mode      = false;
                    targs.pp_stage                = s;
                    targs.pp_in_dev               = (s > 0)       ? ar.pp_act_in  : nullptr;
                    targs.pp_out_dev              = (!is_last_st) ? ar.pp_act_out : nullptr;
                    LoraRuntimeView lora_view{};
                    if (use_lora_chunk) lora_view = eng.lora_mgr_.runtime_view_for_rank(rank, true);
                    targs.lora                    = lora_view.active ? &lora_view : nullptr;
                    eng.arch_->forward_target_rank(eng.ctx_, rank, targs);

                    if (is_last_st) run_pf_last_stage_tail(rank);
                    (void)hipMemcpyAsync(eng.arch_->committed_slot_dev(rank) + sl.slot_id,
                                         &next_cslot, sizeof(int32_t), hipMemcpyHostToDevice, st);
                });
                if (!is_last_st) {
                    (void)eng.ctx_.handoff_stage_activation(s, s + 1, clen, false, false);
                }
            }
        }
        sl.committed_slot = next_cslot;
        if (is_last && need_full_logits) sl.rng_step += 1ULL;

        if (save_after && !is_last && !is_jf) {
            eng.snapshot_prefix_entry(sl.slot_id, chunk_end_kv, is_sys, sl.prompt,
                                      sl.is_mm ? &sl.mm : nullptr, sl.hit_entry_idx, sl.lora_uid);
        }

        // Read back prompt_logprobs computed on this chunk (if requested)
        auto readback_prompt_lp = [&]() {
            if (!want_prompt_lp || n_prompt_rows <= 0) return;
            auto& ar_r = eng.ctx_.arena[root];
            if (!ar_r.chosen_logprobs_dev) return;
            std::vector<float> h_plp(static_cast<size_t>(n_prompt_rows), 0.0f);
            std::vector<int32_t> h_tids;
            std::vector<float> h_tvals;
            (void)hipSetDevice(eng.ctx_.cfg.device_ids[static_cast<size_t>(root)]);
            (void)hipMemcpyAsync(h_plp.data(), ar_r.chosen_logprobs_dev,
                                 static_cast<size_t>(n_prompt_rows) * sizeof(float),
                                 hipMemcpyDeviceToHost, eng.ctx_.main_streams[root]);
            if (top_k_lp > 0 && ar_r.top_logprob_ids_dev && ar_r.top_logprob_vals_dev) {
                const size_t tn = static_cast<size_t>(n_prompt_rows) * static_cast<size_t>(top_k_lp);
                h_tids.resize(tn, -1);
                h_tvals.resize(tn, 0.0f);
                (void)hipMemcpyAsync(h_tids.data(), ar_r.top_logprob_ids_dev,
                                     tn * sizeof(int32_t), hipMemcpyDeviceToHost, eng.ctx_.main_streams[root]);
                (void)hipMemcpyAsync(h_tvals.data(), ar_r.top_logprob_vals_dev,
                                     tn * sizeof(float), hipMemcpyDeviceToHost, eng.ctx_.main_streams[root]);
            }
            (void)hipStreamSynchronize(eng.ctx_.main_streams[root]);
            for (int i = 0; i < n_prompt_rows; ++i) {
                const size_t p_idx = static_cast<size_t>(src_off + 1 + i);
                if (p_idx >= sl.res.prompt_token_logprobs.size()) break;
                auto& info = sl.res.prompt_token_logprobs[p_idx];
                info.token_id = sl.prompt[p_idx];
                info.logprob  = h_plp[static_cast<size_t>(i)];
                info.top_logprobs.clear();
                if (top_k_lp > 0) {
                    info.top_logprobs.reserve(static_cast<size_t>(top_k_lp));
                    for (int k = 0; k < top_k_lp; ++k) {
                        const int32_t tid = h_tids[static_cast<size_t>(i) * static_cast<size_t>(top_k_lp) + static_cast<size_t>(k)];
                        if (tid >= 0) {
                            info.top_logprobs.push_back(TopLogprobEntry{
                                tid, h_tvals[static_cast<size_t>(i) * static_cast<size_t>(top_k_lp) + static_cast<size_t>(k)]
                            });
                        }
                    }
                }
            }
        };

        if (is_jf) {
            sl.jf_feed_pos += clen;
        } else {
            sl.prefill_pos = chunk_end_kv;
        }

        if (!is_last) {
            readback_prompt_lp();
            eng.ctx_.parallel_for_ranks([&](int rank) {
                (void)hipStreamSynchronize(eng.ctx_.main_streams[rank]);
            });
            return;
        }

        // Prefill (or Jump-Forward continue) finished: read next token (+ optional logprobs) from root!
        int32_t tok0 = 0;
        float tok0_lp = 0.0f;
        std::vector<int32_t> tok0_top_ids;
        std::vector<float>   tok0_top_vals;
        (void)hipSetDevice(eng.ctx_.cfg.device_ids[static_cast<size_t>(root)]);
        (void)hipMemcpyAsync(&tok0, eng.ctx_.arena[root].pred_tokens, sizeof(int32_t),
                             hipMemcpyDeviceToHost, eng.ctx_.main_streams[root]);
        if (sl.sampling.logprobs && eng.ctx_.arena[root].chosen_logprobs_dev != nullptr) {
            const int lp_off = n_prompt_rows;
            (void)hipMemcpyAsync(&tok0_lp, eng.ctx_.arena[root].chosen_logprobs_dev + lp_off,
                                 sizeof(float), hipMemcpyDeviceToHost, eng.ctx_.main_streams[root]);
            if (top_k_lp > 0 && eng.ctx_.arena[root].top_logprob_ids_dev && eng.ctx_.arena[root].top_logprob_vals_dev) {
                tok0_top_ids.resize(static_cast<size_t>(top_k_lp), -1);
                tok0_top_vals.resize(static_cast<size_t>(top_k_lp), 0.0f);
                (void)hipMemcpyAsync(tok0_top_ids.data(),
                                     eng.ctx_.arena[root].top_logprob_ids_dev +
                                         static_cast<size_t>(lp_off) * static_cast<size_t>(top_k_lp),
                                     static_cast<size_t>(top_k_lp) * sizeof(int32_t),
                                     hipMemcpyDeviceToHost, eng.ctx_.main_streams[root]);
                (void)hipMemcpyAsync(tok0_top_vals.data(),
                                     eng.ctx_.arena[root].top_logprob_vals_dev +
                                         static_cast<size_t>(lp_off) * static_cast<size_t>(top_k_lp),
                                     static_cast<size_t>(top_k_lp) * sizeof(float),
                                     hipMemcpyDeviceToHost, eng.ctx_.main_streams[root]);
            }
        }
        readback_prompt_lp();
        eng.ctx_.parallel_for_ranks([&](int rank) {
            (void)hipStreamSynchronize(eng.ctx_.main_streams[rank]);
        });

        const auto now = std::chrono::steady_clock::now();
        if (!sl.first_token_emitted) {
            sl.res.ttft_ms         = std::chrono::duration<double, std::milli>(now - sl.t_submit).count();
            sl.t_decode_start      = now;
            sl.t_last_tok          = now;
            sl.first_token_emitted = true;
            eng.metrics_reg_.observe_ttft(sl.res.ttft_ms / 1000.0);
            // Release Best-of-N sibling branches right after branch 0 prefills & snapshots prefix!
            release_deferred_siblings(sl);
        } else {
            const double tpot_s = std::chrono::duration<double>(now - sl.t_last_tok).count();
            if (tpot_s >= 0.0) eng.metrics_reg_.observe_tpot(tpot_s);
            sl.t_last_tok = now;
        }

        if (is_jf) {
            sl.is_jf_continue   = false;
            sl.jf_feed_tokens.clear();
            sl.jf_feed_base_pos = 0;
            sl.jf_feed_pos      = 0;
        }
        sl.is_resumed_preemption = false;
        sl.cur_seq_len           = chunk_end_kv;
        sl.next_anchor           = tok0;
        sl.res.output_tokens[0].push_back(tok0);
        sl.res.total_tokens     += 1;
        total_gen_tokens.fetch_add(1, std::memory_order_relaxed);
        eng.metrics_reg_.add_generated_tokens(1);

        if (ngram_spec_active()) {
            eng.ngram_drafter_.append_token(sl.slot_id, tok0);
        }

        const TokenLogprobInfo* lp_ptr = nullptr;
        if (sl.sampling.logprobs) {
            if (sl.res.output_logprobs.empty()) sl.res.output_logprobs.resize(1);
            TokenLogprobInfo info;
            info.token_id = tok0;
            info.logprob  = tok0_lp;
            if (top_k_lp > 0) {
                info.top_logprobs.reserve(static_cast<size_t>(top_k_lp));
                for (int k = 0; k < top_k_lp; ++k) {
                    if (tok0_top_ids[static_cast<size_t>(k)] >= 0) {
                        info.top_logprobs.push_back(TopLogprobEntry{
                            tok0_top_ids[static_cast<size_t>(k)],
                            tok0_top_vals[static_cast<size_t>(k)]
                        });
                    }
                }
            }
            sl.res.output_logprobs[0].push_back(std::move(info));
            lp_ptr = &sl.res.output_logprobs[0].back();
        }

        if (!emit_token_cb(sl, tok0, lp_ptr)) {
            finish_slot(sl, FinishReason::kAborted);
            return;
        }
        if (is_stop_tok(tok0, eng.ctx_.manifest, sl.sampling, sl.stop_on_eos)) {
            finish_slot(sl, FinishReason::kStop);
            return;
        }
        if (static_cast<int>(sl.res.output_tokens[0].size()) >= sl.max_new_tokens ||
            sl.cur_seq_len >= eng.ctx_.cfg.max_seq_len - 1) {
            finish_slot(sl, FinishReason::kLength);
            return;
        }

        // Preserve final ping-pong committed_slot and upload req_seq_lens on ALL ranks before kDecode/JF!
        eng.ctx_.parallel_for_ranks([&](int rank) {
            const hipStream_t st = eng.ctx_.main_streams[rank];
            (void)hipMemcpyAsync(eng.arch_->committed_slot_dev(rank) + sl.slot_id,
                                 &sl.committed_slot, sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(eng.arch_->req_seq_lens_dev(rank) + sl.slot_id,
                                 &sl.cur_seq_len, sizeof(int32_t), hipMemcpyHostToDevice, st);
        });

        // Advance GrammarMatcher & check for deterministic Jump-Forward!
        if (sl.has_grammar && sl.vocab_index != nullptr) {
            (void)sl.matcher.advance_token(*sl.vocab_index, tok0);
            if (maybe_trigger_jump_forward(sl, bt_dirty)) {
                return;
            }
        }

        // Seed initial K MTP draft tokens at position cur_seq_len - 1 on last_stage!
        if (do_mtp) {
            const int     last_p   = std::max(0, sl.cur_seq_len - 1);
            const int64_t seed_pos = static_cast<int64_t>(last_p);
            const int64_t seed_kv  = eng.kv_pool_.phys_kv_slot(sl.slot_id, last_p);

            eng.ctx_.parallel_for_stage(last_s, [&](int rank) {
                auto& ar = eng.ctx_.arena[rank];
                const hipStream_t st = eng.ctx_.main_streams[rank];
                const bool is_root   = (rank == root);
                (void)hipMemcpyAsync(ar.step_req_slots, &sl.slot_id, sizeof(int32_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(ar.mtp_cur_ids, &tok0, sizeof(int32_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(ar.mtp_cur_pos, &seed_pos, sizeof(int64_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(ar.mtp_cur_kv_slots, &seed_kv, sizeof(int64_t), hipMemcpyHostToDevice, st);
                const uint8_t* prev_h_s =
                    static_cast<const uint8_t*>(ar.prefill_prev_h) +
                    static_cast<size_t>(sl.slot_id) * static_cast<size_t>(state_dim) * sizeof(uint16_t);
                (void)hipMemcpyAsync(ar.mtp_cur_h, prev_h_s,
                                     static_cast<size_t>(state_dim) * sizeof(uint16_t),
                                     hipMemcpyDeviceToDevice, st);
                if (sl.has_mrope) {
                    (void)hipMemcpyAsync(ar.step_mrope_pos_3d,
                                         sl.mm.mrope_pos_3d.data() + static_cast<size_t>(last_p) * 3ULL,
                                         3ULL * sizeof(int64_t), hipMemcpyHostToDevice, st);
                    (void)hipMemcpyAsync(ar.step_rope_delta_dev, &sl.rope_delta, sizeof(int64_t),
                                         hipMemcpyHostToDevice, st);
                    (void)hipMemcpyAsync(ar.mtp_rope_delta_dev, &sl.rope_delta, sizeof(int64_t),
                                         hipMemcpyHostToDevice, st);
                }

                for (int dk = 0; dk < K; ++dk) {
                    MtpForwardArgs dargs{};
                    dargs.num_reqs                = 1;
                    dargs.num_tokens              = 1;
                    dargs.next_ids_dev            = ar.mtp_cur_ids;
                    dargs.h_in_dev                = ar.mtp_cur_h;
                    dargs.positions_dev           = ar.mtp_cur_pos;
                    dargs.kv_slots_dev            = ar.mtp_cur_kv_slots;
                    dargs.tok_req_slot_dev        = ar.step_req_slots;
                    dargs.max_ctx_len             = compute_max_step_ctx(sl.cur_seq_len, K);
                    dargs.h_out_dev               = ar.mtp_h_b;
                    dargs.preds_out_dev           = ar.mtp_step_preds;
                    dargs.use_mm_embeds           = false;
                    dargs.use_mrope               = (dk == 0 && sl.has_mrope);
                    dargs.use_rope_delta          = (dk > 0 && sl.has_mrope);
                    dargs.single_prefill_req_slot = sl.slot_id;
                    dargs.output_full_logits      = need_full_logits;
                    dargs.is_prefill              = false;
                    eng.arch_->forward_mtp_rank(eng.ctx_, rank, dargs);
                    std::swap(ar.mtp_cur_h, ar.mtp_h_b);

                    const int32_t* dk_preds = ar.mtp_step_preds;
                    if (need_full_logits) {
                        sybila_xgmi_barrier(&eng.ctx_.xgmi_peers[rank], st);
                        if (is_root) {
                            sybila_gather_logits_f32(&eng.ctx_.logits_peers, ar.full_logits_f32, 1, st);
                            if (sl.has_logit_bias) {
                                sybila_apply_vocab_bitmask_and_bias(
                                    ar.full_logits_f32, nullptr, 0,
                                    ar.logit_bias_ids_dev, ar.logit_bias_vals_dev, ar.logit_bias_counts_dev,
                                    GpuContext::max_logit_bias_per_req,
                                    ar.step_req_slots, 1, 1, vocab_size, st);
                            }
                            sybila_apply_penalties_and_filter_probs(
                                ar.full_logits_f32, ar.sampling_argmax,
                                ar.prompt_seen_bits, ar.gen_token_counts,
                                ar.sampling_descs, ar.step_req_slots,
                                (dk > 0) ? ar.draft_tokens : nullptr,
                                (dk > 0) ? K : 0,
                                0, dk, 1, 1, vocab_size, st);
                            sybila_sample_and_record_tokens(
                                ar.full_logits_f32, ar.sampling_argmax,
                                ar.sampling_descs, ar.step_req_slots,
                                ar.sampling_draft_preds, ar.draft_probs_f32,
                                dk, kMaxSpecK, nullptr,
                                static_cast<uint32_t>(100 + dk),
                                1, vocab_size, st);
                        }
                        sybila_xgmi_barrier(&eng.ctx_.xgmi_peers[rank], st);
                        dk_preds = eng.ctx_.arena[root].sampling_draft_preds;
                    }

                    sybila_mtp_advance_draft_step(
                        dk_preds, ar.step_req_slots,
                        eng.arch_->block_table_dev(rank), eng.kv_pool_.max_blocks_per_req(),
                        eng.kv_pool_.block_size(),
                        ar.draft_tokens, ar.mtp_cur_ids, ar.mtp_cur_pos, ar.mtp_cur_kv_slots,
                        dk, 1, K, st);
                }
                if ((K & 1) != 0) {
                    (void)hipMemcpyAsync(ar.mtp_h_b, ar.mtp_cur_h,
                                         static_cast<size_t>(state_dim) * sizeof(uint16_t),
                                         hipMemcpyDeviceToDevice, st);
                    std::swap(ar.mtp_cur_h, ar.mtp_h_b);
                }
                if (need_full_logits && is_root) {
                    sybila_advance_rng_steps(ar.sampling_descs, ar.step_req_slots, 1, st);
                }
            });
            if (need_full_logits) sl.rng_step += 1ULL;
        }

        sl.state = SlotState::kDecode;
        if (do_mtp || do_dspark) {
            (void)hipSetDevice(eng.ctx_.cfg.device_ids[static_cast<size_t>(root)]);
            (void)hipMemcpyAsync(sl.pending_drafts, eng.ctx_.arena[root].draft_tokens,
                                 static_cast<size_t>(K) * sizeof(int32_t),
                                 hipMemcpyDeviceToHost, eng.ctx_.main_streams[root]);
            (void)hipStreamSynchronize(eng.ctx_.main_streams[root]);
            sl.drafts_ready       = true;
            sl.num_pending_drafts = K;
        } else {
            sl.drafts_ready       = false;
            sl.num_pending_drafts = 0;
        }
    }

    // Run 1 decode batch step across all kDecode slots (supports grammar, logprobs, bias, Sliding-K, N-gram, preemption!)
    void step_decode_batch(bool& bt_dirty) {
        std::vector<int> dec_slots;
        for (int i = 0; i < static_cast<int>(slots.size()); ++i) {
            if (slots[static_cast<size_t>(i)].state == SlotState::kDecode) {
                dec_slots.push_back(i);
            }
        }
        if (dec_slots.empty()) return;

        // Enforce tight-KV headroom (2 * qlen!) BEFORE launch — preempt lowest-priority victim on OOM!
        const bool use_ngram_mode = ngram_spec_active();
        const int max_possible_k  = use_ngram_mode
            ? std::max(eng.ctx_.cfg.spec_k, eng.ctx_.cfg.ngram_spec_k)
            : eng.ctx_.cfg.spec_k;
        for (size_t idx = 0; idx < dec_slots.size(); ) {
            const int sid = dec_slots[idx];
            auto& sl = slots[static_cast<size_t>(sid)];
            if (sl.state != SlotState::kDecode) {
                dec_slots.erase(dec_slots.begin() + static_cast<std::ptrdiff_t>(idx));
                continue;
            }
            const int target = compute_tight_kv_target_len(
                sl.cur_seq_len, max_possible_k, eng.ctx_.cfg.max_seq_len);
            const int before = eng.kv_pool_.slot_mapped_blocks(sid);
            bool allocated = eng.ensure_req_kv_capacity(sid, target, sl.hit_entry_idx);
            while (!allocated) {
                const int victim = preempt_victim_for(sid, bt_dirty);
                if (victim < 0) break;
                // Remove victim from dec_slots if it was in this batch
                for (size_t j = 0; j < dec_slots.size(); ++j) {
                    if (dec_slots[j] == victim) {
                        dec_slots.erase(dec_slots.begin() + static_cast<std::ptrdiff_t>(j));
                        if (j < idx) --idx;
                        break;
                    }
                }
                allocated = eng.ensure_req_kv_capacity(sid, target, sl.hit_entry_idx);
            }
            if (!allocated) {
                finish_slot(sl, FinishReason::kError);
                dec_slots.erase(dec_slots.begin() + static_cast<std::ptrdiff_t>(idx));
                continue;
            }
            if (eng.kv_pool_.slot_mapped_blocks(sid) != before) bt_dirty = true;
            ++idx;
        }
        if (dec_slots.empty()) return;

        if (bt_dirty) {
            eng.upload_block_tables();
            bt_dirty = false;
        }

        // Gather batch properties after preemption filtering
        const int B = static_cast<int>(dec_slots.size());
        bool any_full_logits = false;
        bool any_stochastic  = false;
        bool any_grammar     = false;
        bool any_logit_bias  = false;
        bool any_logprobs    = false;
        bool any_mrope       = false;
        bool any_lora        = false;
        int  max_top_k       = 0;
        int  max_c           = 0;
        int  min_pending_k   = kMaxSpecK;
        bool all_ready       = true;

        for (int sid : dec_slots) {
            const auto& sl = slots[static_cast<size_t>(sid)];
            if (sl.needs_full_logits())       any_full_logits = true;
            if (sl.sampling.is_stochastic())  any_stochastic  = true;
            if (sl.has_grammar)               any_grammar     = true;
            if (sl.has_logit_bias)            any_logit_bias  = true;
            if (sl.lora_slot_id >= 0)         any_lora        = true;
            if (sl.sampling.logprobs) {
                any_logprobs = true;
                max_top_k = std::max(
                    max_top_k, std::clamp(sl.sampling.top_logprobs, 0, GpuContext::max_top_logprobs));
            }
            if (sl.has_mrope) any_mrope = true;
            if (sl.cur_seq_len > max_c) max_c = sl.cur_seq_len;
            if (!sl.drafts_ready) {
                all_ready     = false;
                min_pending_k = 0;
            } else {
                min_pending_k = std::min(min_pending_k, sl.num_pending_drafts);
            }
        }
        if (!all_ready) min_pending_k = 0;

        // Determine speculative depth (verify_k, draft_k) or Prompt Lookup N-gram speculation!
        int  verify_k  = 0;
        int  draft_k   = 0;
        bool use_ngram = false;
        std::vector<int> ngram_proposed_per_slot;
        std::vector<std::array<int32_t, kMaxSpecK>> ngram_drafts;

        const bool has_model_spec =
            eng.arch_->is_spec_loaded() && (eng.ctx_.cfg.spec_k > 0);

        if (has_model_spec) {
            if (eng.ctx_.cfg.enable_sliding_k && !any_grammar) {
                for (int sid : dec_slots) {
                    const auto& sl = slots[static_cast<size_t>(sid)];
                    eng.sliding_k_.set_slot_context(sid, sl.sampling.temperature, sl.cur_seq_len, -1);
                }
                const int sk_want = std::clamp(
                    eng.sliding_k_.select_batch_k(dec_slots.data(), B, -1, !any_full_logits),
                    0, eng.ctx_.cfg.spec_k);
                draft_k  = sk_want;
                verify_k = std::min(sk_want, min_pending_k);
            } else {
                draft_k  = eng.ctx_.cfg.spec_k;
                verify_k = std::min(draft_k, min_pending_k);
            }
        } else if (use_ngram_mode && !any_stochastic) {
            // Zero-weight Prompt Lookup N-gram speculation (greedy / greedy+penalties/bias/logprobs/grammar)
            int k_want = std::clamp(eng.ctx_.cfg.ngram_spec_k, 1, kMaxSpecK);
            for (int sid : dec_slots) {
                const int rem_seq = (eng.ctx_.cfg.max_seq_len - 2) - slots[static_cast<size_t>(sid)].cur_seq_len;
                k_want = std::min(k_want, std::max(0, rem_seq));
            }
            if (k_want > 0) {
                ngram_proposed_per_slot.assign(static_cast<size_t>(B), 0);
                ngram_drafts.assign(static_cast<size_t>(B), {});
                int k_ng = 0;
                for (int r = 0; r < B; ++r) {
                    const int sid = dec_slots[static_cast<size_t>(r)];
                    const int got = eng.ngram_drafter_.propose_draft(
                        sid, k_want, ngram_drafts[static_cast<size_t>(r)].data());
                    ngram_proposed_per_slot[static_cast<size_t>(r)] = got;
                    if (got > k_ng) k_ng = got;
                }
                if (k_ng > 0) {
                    use_ngram = true;
                    verify_k  = k_ng;
                    draft_k   = 0;
                }
            }
        }

        // Guard sequence-length upper bound so pos + j never exceeds max_seq_len - 1!
        int min_seq_headroom = eng.ctx_.cfg.max_seq_len;
        for (int sid : dec_slots) {
            const int rem = (eng.ctx_.cfg.max_seq_len - 1) - slots[static_cast<size_t>(sid)].cur_seq_len;
            min_seq_headroom = std::min(min_seq_headroom, std::max(0, rem));
        }
        if (verify_k > min_seq_headroom) verify_k = min_seq_headroom;
        if (draft_k  > min_seq_headroom) draft_k  = min_seq_headroom;

        // Speculative Decoding over Constrained Decoding (SpecGrammarVerifier):
        // Probes DFA draft prefix in ~0.5 us/slot, clamps verify_k to safe batch prefix,
        // and builds per-position bitmasks for K>0 without ever turning off MTP/DSpark/N-gram!
        const int  root       = eng.ctx_.last_stage_root();
        const bool use_dec_st = eng.ctx_.cfg.enable_track_a_cumask && eng.ctx_.track_a_streams_ready;
        bool use_per_row_bm   = false;
        if (any_grammar) {
            std::vector<grammar::BatchSlotSpecInput> g_inputs(static_cast<size_t>(B));
            for (int r = 0; r < B; ++r) {
                const int sid = dec_slots[static_cast<size_t>(r)];
                const auto& sl = slots[static_cast<size_t>(sid)];
                g_inputs[static_cast<size_t>(r)].req_slot = sid;
                if (sl.has_grammar && sl.vocab_index != nullptr) {
                    g_inputs[static_cast<size_t>(r)].matcher = &sl.matcher;
                    g_inputs[static_cast<size_t>(r)].vocab   = sl.vocab_index;
                }
                if (use_ngram) {
                    g_inputs[static_cast<size_t>(r)].pending_drafts     = ngram_drafts[static_cast<size_t>(r)].data();
                    g_inputs[static_cast<size_t>(r)].num_pending_drafts = ngram_proposed_per_slot[static_cast<size_t>(r)];
                } else {
                    g_inputs[static_cast<size_t>(r)].pending_drafts     = sl.pending_drafts;
                    g_inputs[static_cast<size_t>(r)].num_pending_drafts = sl.drafts_ready ? sl.num_pending_drafts : 0;
                }
            }
            grammar::BatchSpecGrammarPlan g_plan;
            grammar::SpecGrammarVerifier::plan_batch_verification(
                g_inputs.data(), B, verify_k, g_plan, eng.ctx_.arena[root].bitmask_words);
            verify_k       = g_plan.batch_verify_k;
            use_per_row_bm = g_plan.use_per_row_bitmask;
            if (use_per_row_bm) {
                eng.upload_per_row_bitmasks(g_plan.packed_bitmasks.data(), g_plan.total_rows, use_dec_st);
            } else {
                for (int sid : dec_slots) {
                    const auto& sl = slots[static_cast<size_t>(sid)];
                    if (sl.has_grammar && sl.vocab_index != nullptr) {
                        eng.update_slot_bitmask(sid, sl.matcher, *sl.vocab_index, use_dec_st);
                    }
                }
            }
        }
        if (use_ngram && verify_k <= 0)  use_ngram = false;
        const int  qlen       = verify_k + 1;

        if (any_lora) {
            const uint64_t lver = eng.lora_mgr_.topology_version();
            if (lver != eng.last_lora_graph_ver_) {
                eng.graphs_.clear_lora_graphs(eng.ctx_);
                eng.last_lora_graph_ver_ = lver;
            }
        }

        DecodeStepExtras extras{};
        extras.apply_bitmask    = any_grammar;
        extras.per_row_bitmask  = use_per_row_bm;
        extras.apply_bias       = any_logit_bias;
        extras.compute_logprobs = any_logprobs;
        extras.top_logprobs_k   = max_top_k;
        extras.skip_spec_draft  = use_ngram;
        extras.draft_k          = use_ngram ? 0 : draft_k;
        extras.has_lora         = any_lora;

        auto drain_batch_results = [&](const std::vector<int>& slot_ids,
                                       size_t slot_ring,
                                       const int32_t* drafts_ptr,
                                       double step_ms,
                                       const float* chosen_lp_ptr,
                                       const int32_t* top_lp_ids_ptr,
                                       const float* top_lp_vals_ptr,
                                       int lp_top_k_stride,
                                       const std::vector<int>* ng_proposed_ptr) {
            const int32_t* r_nacc = eng.ctx_.arena[root].pinned_ring_nacc +
                                    slot_ring * static_cast<size_t>(eng.ctx_.cfg.max_batch_size);
            const int32_t* r_toks = eng.ctx_.arena[root].pinned_ring_toks +
                                    slot_ring * static_cast<size_t>(eng.ctx_.cfg.max_batch_size) *
                                    static_cast<size_t>(kMaxSpecK + 1);
            const int nb   = static_cast<int>(slot_ids.size());
            const auto now = std::chrono::steady_clock::now();

            for (int r = 0; r < nb; ++r) {
                const int sid = slot_ids[static_cast<size_t>(r)];
                auto& sl = slots[static_cast<size_t>(sid)];
                const int nacc = std::clamp(r_nacc[r], 1, verify_k + 1);
                sl.cur_seq_len    += nacc;
                sl.committed_slot  = (sl.committed_slot + nacc) % kStatePoolSlots;
                if (any_full_logits) sl.rng_step += 1ULL;
                sl.res.total_steps += 1;

                const double dt_s = std::chrono::duration<double>(now - sl.t_last_tok).count();
                if (dt_s >= 0.0 && nacc > 0) {
                    eng.metrics_reg_.observe_tpot(dt_s / static_cast<double>(nacc));
                }
                sl.t_last_tok = now;

                const int accepted_drafts = std::max(0, nacc - 1);
                if (use_ngram) {
                    const int ng_prop = (ng_proposed_ptr && static_cast<size_t>(r) < ng_proposed_ptr->size())
                        ? (*ng_proposed_ptr)[static_cast<size_t>(r)]
                        : 0;
                    const int ng_acc = std::min(accepted_drafts, ng_prop);
                    if (ng_prop > 0) {
                        sl.res.ngram_accepted_tokens += ng_acc;
                        eng.metrics_reg_.record_ngram_step(ng_prop, ng_acc);
                    }
                } else {
                    if (verify_k > 0) {
                        eng.metrics_reg_.record_spec_step(verify_k, accepted_drafts);
                    }
                    if (eng.ctx_.cfg.enable_sliding_k && has_model_spec && !any_grammar) {
                        // Do not feed a K=0 seed/probe step (verify_k==0 && draft_k>0) as a K=0 miss!
                        if (verify_k > 0 || draft_k == 0) {
                            eng.sliding_k_.observe(sid, verify_k, accepted_drafts, step_ms);
                        }
                    }
                }

                bool finished = false;
                FinishReason fr = FinishReason::kRunning;
                int32_t last_tok = sl.next_anchor;
                int32_t emitted_buf[kMaxSpecK + 1] = {};
                int emitted_cnt = 0;

                for (int j = 0; j < nacc; ++j) {
                    const int32_t tok = r_toks[static_cast<size_t>(r) * static_cast<size_t>(kMaxSpecK + 1) + static_cast<size_t>(j)];
                    last_tok = tok;
                    emitted_buf[emitted_cnt++] = tok;
                    sl.res.output_tokens[0].push_back(tok);
                    sl.res.total_tokens += 1;
                    total_gen_tokens.fetch_add(1, std::memory_order_relaxed);
                    eng.metrics_reg_.add_generated_tokens(1);

                    const TokenLogprobInfo* lp_ptr = nullptr;
                    if (sl.sampling.logprobs && chosen_lp_ptr != nullptr) {
                        if (sl.res.output_logprobs.empty()) sl.res.output_logprobs.resize(1);
                        const size_t row_idx = static_cast<size_t>(r * qlen + j);
                        TokenLogprobInfo info;
                        info.token_id = tok;
                        info.logprob  = chosen_lp_ptr[row_idx];
                        const int want_k = std::min(
                            std::clamp(sl.sampling.top_logprobs, 0, GpuContext::max_top_logprobs),
                            lp_top_k_stride);
                        if (want_k > 0 && top_lp_ids_ptr && top_lp_vals_ptr) {
                            info.top_logprobs.reserve(static_cast<size_t>(want_k));
                            for (int tk = 0; tk < want_k; ++tk) {
                                const size_t off = row_idx * static_cast<size_t>(lp_top_k_stride) + static_cast<size_t>(tk);
                                const int32_t tid = top_lp_ids_ptr[off];
                                if (tid >= 0) {
                                    info.top_logprobs.push_back(TopLogprobEntry{tid, top_lp_vals_ptr[off]});
                                }
                            }
                        }
                        sl.res.output_logprobs[0].push_back(std::move(info));
                        lp_ptr = &sl.res.output_logprobs[0].back();
                    }

                    if (!emit_token_cb(sl, tok, lp_ptr)) {
                        finished = true;
                        fr = FinishReason::kAborted;
                        break;
                    }
                    if (is_stop_tok(tok, eng.ctx_.manifest, sl.sampling, sl.stop_on_eos)) {
                        finished = true;
                        fr = FinishReason::kStop;
                        break;
                    }
                    if (static_cast<int>(sl.res.output_tokens[0].size()) >= sl.max_new_tokens ||
                        sl.cur_seq_len >= eng.ctx_.cfg.max_seq_len - 1) {
                        finished = true;
                        fr = FinishReason::kLength;
                        break;
                    }
                }

                if (finished) {
                    finish_slot(sl, fr);
                } else {
                    sl.next_anchor = last_tok;
                    if (use_ngram_mode && emitted_cnt > 0) {
                        eng.ngram_drafter_.append_tokens(sid, emitted_buf, emitted_cnt);
                    }
                    if (sl.has_grammar && sl.vocab_index != nullptr) {
                        grammar::EmittedVerifyResult ev_res{};
                        int safe_cnt = 0;
                        grammar::SpecGrammarVerifier::verify_and_advance_emitted(
                            sl.matcher, *sl.vocab_index, emitted_buf, emitted_cnt, &safe_cnt, &ev_res);
                        if (ev_res.ready_for_jump_forward && maybe_trigger_jump_forward(sl, bt_dirty)) {
                            continue;
                        }
                    }
                    if (!use_ngram && draft_k > 0 && drafts_ptr != nullptr) {
                        for (int dk = 0; dk < draft_k; ++dk) {
                            sl.pending_drafts[dk] = drafts_ptr[static_cast<size_t>(r * draft_k + dk)];
                        }
                        sl.drafts_ready       = true;
                        sl.num_pending_drafts = draft_k;
                    } else {
                        sl.drafts_ready       = false;
                        sl.num_pending_drafts = 0;
                    }
                }
            }
        };

        const bool graph_k_ok = use_ngram ? true : (verify_k == draft_k);
        const bool allow_graph =
            eng.ctx_.cfg.enable_hipgraph &&
            !eng.ctx_.cfg.profile_stages &&
            !any_grammar &&
            !any_logprobs &&
            graph_k_ok;

        // --------------------------------------------------------------------
        // Hybrid PP x TP Wave-Pipelined Micro-Batch Decode (pp_size > 1)!
        // --------------------------------------------------------------------
        if (eng.ctx_.is_pp_enabled()) {
            const int pp     = eng.ctx_.pp_size;
            const int last_s = pp - 1;
            const int M      = (any_logprobs || any_grammar) ? 1 : std::min(pp, B);

            struct MicroBatch {
                std::vector<int>     slot_ids;
                std::vector<int32_t> h_rslots;
                std::vector<int32_t> h_ids;
                std::vector<int64_t> h_pos;
                std::vector<int64_t> h_kv;
                std::vector<int32_t> h_treq;
                std::vector<int64_t> h_deltas;
                std::vector<int64_t> h_mtp_deltas;
                std::vector<int32_t> h_lora;
                int     nb               = 0;
                int     max_step_ctx     = 0;
                int     sparse_mode      = 0;
                bool    any_full_logits  = false;
                bool    any_mrope        = false;
                bool    any_bias         = false;
                bool    any_lora         = false;
            };
            std::vector<MicroBatch> mbs(static_cast<size_t>(M));
            for (int m = 0; m < M; ++m) {
                const int s0 = (m * B) / M;
                const int s1 = ((m + 1) * B) / M;
                auto& mb = mbs[static_cast<size_t>(m)];
                mb.nb = s1 - s0;
                mb.slot_ids.assign(dec_slots.begin() + s0, dec_slots.begin() + s1);
                mb.h_rslots.resize(static_cast<size_t>(mb.nb));
                mb.h_ids.assign(static_cast<size_t>(mb.nb * qlen), 0);
                mb.h_pos.assign(static_cast<size_t>(mb.nb * qlen), 0);
                mb.h_kv.assign(static_cast<size_t>(mb.nb * qlen), -1);
                mb.h_treq.assign(static_cast<size_t>(mb.nb * qlen), 0);
                mb.h_deltas.assign(static_cast<size_t>(mb.nb * qlen), 0);
                mb.h_mtp_deltas.assign(static_cast<size_t>(mb.nb), 0);
                int mb_max_c = 0;
                for (int r = 0; r < mb.nb; ++r) {
                    const auto& sl = slots[static_cast<size_t>(mb.slot_ids[static_cast<size_t>(r)])];
                    mb.h_rslots[static_cast<size_t>(r)] = sl.slot_id;
                    if (sl.needs_full_logits()) mb.any_full_logits = true;
                    if (sl.has_logit_bias)      mb.any_bias        = true;
                    if (sl.lora_slot_id >= 0)   mb.any_lora        = true;
                    const int64_t r_delta = sl.has_mrope ? sl.rope_delta : 0;
                    if (sl.has_mrope) mb.any_mrope = true;
                    mb.h_mtp_deltas[static_cast<size_t>(r)] = r_delta;
                    if (sl.cur_seq_len > mb_max_c) mb_max_c = sl.cur_seq_len;
                    mb.h_ids[static_cast<size_t>(r * qlen)] = sl.next_anchor;
                    for (int dk = 0; dk < verify_k; ++dk) {
                        mb.h_ids[static_cast<size_t>(r * qlen + 1 + dk)] = sl.pending_drafts[dk];
                    }
                    for (int j = 0; j < qlen; ++j) {
                        mb.h_pos[static_cast<size_t>(r * qlen + j)]    = static_cast<int64_t>(sl.cur_seq_len + j);
                        mb.h_kv[static_cast<size_t>(r * qlen + j)]     = eng.kv_pool_.phys_kv_slot(sl.slot_id, sl.cur_seq_len + j);
                        mb.h_treq[static_cast<size_t>(r * qlen + j)]   = sl.slot_id;
                        mb.h_deltas[static_cast<size_t>(r * qlen + j)] = r_delta;
                    }
                }
                if (mb.any_lora) {
                    mb.h_lora.assign(static_cast<size_t>(mb.nb * qlen), -1);
                    for (int r = 0; r < mb.nb; ++r) {
                        const int ls = slots[static_cast<size_t>(mb.slot_ids[static_cast<size_t>(r)])].lora_slot_id;
                        for (int j = 0; j < qlen; ++j) mb.h_lora[static_cast<size_t>(r * qlen + j)] = ls;
                    }
                }
                mb.max_step_ctx = compute_max_step_ctx(mb_max_c, verify_k);
                mb.sparse_mode  = compute_sparse_mode(
                    eng.arch_->capabilities(), eng.ctx_.cfg.enable_short_bypass, mb.max_step_ctx);
            }

            auto upload_mb_rank = [&](int rank, const MicroBatch& mb) {
                auto& ar = eng.ctx_.arena[rank];
                const hipStream_t st = eng.ctx_.decode_stream(rank, use_dec_st);
                (void)hipMemcpyAsync(ar.step_req_slots, mb.h_rslots.data(),
                                     mb.h_rslots.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(ar.step_input_ids, mb.h_ids.data(),
                                     mb.h_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(ar.step_positions, mb.h_pos.data(),
                                     mb.h_pos.size() * sizeof(int64_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(ar.step_kv_slots, mb.h_kv.data(),
                                     mb.h_kv.size() * sizeof(int64_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(ar.step_tok_req_slot, mb.h_treq.data(),
                                     mb.h_treq.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
                if (mb.any_mrope) {
                    (void)hipMemcpyAsync(ar.step_rope_delta_dev, mb.h_deltas.data(),
                                         mb.h_deltas.size() * sizeof(int64_t), hipMemcpyHostToDevice, st);
                    (void)hipMemcpyAsync(ar.mtp_rope_delta_dev, mb.h_mtp_deltas.data(),
                                         mb.h_mtp_deltas.size() * sizeof(int64_t), hipMemcpyHostToDevice, st);
                }
                if (mb.any_lora) {
                    eng.lora_mgr_.upload_step_token_slots(rank, mb.h_lora.data(), mb.nb * qlen, st);
                }
            };

            if (allow_graph) {
                for (int m = 0; m < M; ++m) {
                    const auto& mb = mbs[static_cast<size_t>(m)];
                    DecodeStepExtras mb_ex = extras;
                    mb_ex.apply_bias = mb.any_bias;
                    mb_ex.has_lora   = mb.any_lora;
                    for (int s = 0; s < pp; ++s) {
                        UnifiedGraphKey gk{};
                        gk.num_reqs         = mb.nb;
                        gk.spec_k           = verify_k;
                        gk.sparse_mode      = mb.sparse_mode;
                        gk.use_rope_delta   = mb.any_mrope;
                        gk.stochastic_mode  = mb.any_full_logits;
                        gk.track_a_cumask   = eng.ctx_.track_a_streams_ready;
                        gk.pp_stage         = s;
                        gk.apply_logit_bias = mb.any_bias;
                        gk.skip_spec_draft  = false;
                        gk.has_lora         = mb.any_lora;
                        if (!eng.graphs_.get_exec_raw(gk, eng.ctx_.global_rank(s, 0))) {
                            if (eng.arch_->needs_host_step_prep()) {
                                eng.arch_->prepare_host_step(eng.ctx_, mb.h_ids.data(), mb.h_pos.data(),
                                                             mb.h_treq.data(), mb.nb * qlen, use_dec_st, s);
                            }
                            eng.ctx_.parallel_for_stage(s, [&](int rank) { upload_mb_rank(rank, mb); });
                            (void)eng.graphs_.ensure_captured(eng.ctx_, gk, [&](int rank) {
                                eng.run_decode_stage_rank(rank, s, mb.nb, verify_k, mb.max_step_ctx,
                                                          mb.any_full_logits, mb.any_mrope, true, nullptr, &mb_ex);
                            });
                        }
                    }
                }
            }

            const uint64_t zero64 = 0ULL;
            eng.ctx_.parallel_for_stage(last_s, [&](int rank) {
                auto& ar = eng.ctx_.arena[rank];
                const hipStream_t st = eng.ctx_.decode_stream(rank, use_dec_st);
                (void)hipMemcpyAsync(ar.dev_ring_seq, &zero64, sizeof(uint64_t), hipMemcpyHostToDevice, st);
                if (rank == root) {
                    *ar.pinned_ring_seq  = 0ULL;
                    *ar.device_stop_flag = 0u;
                }
            });

            const auto t0 = std::chrono::steady_clock::now();
            const int num_waves = M + pp - 1;
            const size_t mb_draft_stride =
                static_cast<size_t>(eng.ctx_.cfg.max_batch_size) * static_cast<size_t>(kMaxSpecK);

            for (int w = 0; w < num_waves; ++w) {
                if (eng.arch_->needs_host_step_prep()) {
                    for (int s = 0; s < pp; ++s) {
                        const int m = w - s;
                        if (m < 0 || m >= M) continue;
                        const auto& mb = mbs[static_cast<size_t>(m)];
                        eng.arch_->prepare_host_step(eng.ctx_, mb.h_ids.data(), mb.h_pos.data(),
                                                     mb.h_treq.data(), mb.nb * qlen, use_dec_st, s);
                    }
                }
                eng.ctx_.parallel_for_ranks([&](int rank) {
                    const int s = eng.ctx_.stage_of(rank);
                    const int m = w - s;
                    if (m < 0 || m >= M) return;
                    const auto& mb = mbs[static_cast<size_t>(m)];
                    const hipStream_t st = eng.ctx_.decode_stream(rank, use_dec_st);

                    upload_mb_rank(rank, mb);

                    void* raw_exec = nullptr;
                    if (allow_graph) {
                        UnifiedGraphKey gk{};
                        gk.num_reqs         = mb.nb;
                        gk.spec_k           = verify_k;
                        gk.sparse_mode      = mb.sparse_mode;
                        gk.use_rope_delta   = mb.any_mrope;
                        gk.stochastic_mode  = mb.any_full_logits;
                        gk.track_a_cumask   = eng.ctx_.track_a_streams_ready;
                        gk.pp_stage         = s;
                        gk.apply_logit_bias = mb.any_bias;
                        gk.skip_spec_draft  = false;
                        gk.has_lora         = mb.any_lora;
                        raw_exec = eng.graphs_.get_exec_raw(gk, rank);
                    }
                    if (raw_exec) {
                        (void)hipGraphLaunch(static_cast<hipGraphExec_t>(raw_exec), st);
                    } else {
                        DecodeStepExtras mb_ex = extras;
                        mb_ex.apply_bias = mb.any_bias;
                        mb_ex.has_lora   = mb.any_lora;
                        eng.run_decode_stage_rank(rank, s, mb.nb, verify_k, mb.max_step_ctx,
                                                  mb.any_full_logits, mb.any_mrope, false, nullptr, &mb_ex);
                    }

                    if (s == last_s && draft_k > 0 && rank == root && eng.ctx_.arena[root].pinned_mb_drafts) {
                        int32_t* dst_d = eng.ctx_.arena[root].pinned_mb_drafts +
                                         static_cast<size_t>(m) * mb_draft_stride;
                        (void)hipMemcpyAsync(dst_d, eng.ctx_.arena[root].draft_tokens,
                                             static_cast<size_t>(mb.nb * draft_k) * sizeof(int32_t),
                                             hipMemcpyDeviceToHost, st);
                    }
                    (void)hipEventRecord(eng.ctx_.pp_stage_done_ev[rank], st);
                });

                for (int s = 0; s < last_s; ++s) {
                    const int m = w - s;
                    if (m < 0 || m >= M) continue;
                    const bool dst_was_active = ((w - (s + 1)) >= 0 && (w - (s + 1)) < M);
                    (void)eng.ctx_.handoff_stage_activation(
                        s, s + 1, mbs[static_cast<size_t>(m)].nb * qlen,
                        /*wait_dst_consumed=*/dst_was_active,
                        /*use_dec_streams=*/use_dec_st);
                }
            }

            while (__atomic_load_n(eng.ctx_.arena[root].pinned_ring_seq, __ATOMIC_ACQUIRE) <
                   static_cast<uint64_t>(M)) {
                std::this_thread::yield();
            }

            std::vector<float> h_chosen_lp;
            std::vector<int32_t> h_top_ids;
            std::vector<float> h_top_vals;
            if (draft_k > 0 || any_logprobs) {
                (void)hipSetDevice(eng.ctx_.cfg.device_ids[static_cast<size_t>(root)]);
                const hipStream_t dec_st0 = eng.ctx_.decode_stream(root, use_dec_st);
                if (any_logprobs && M == 1 && eng.ctx_.arena[root].chosen_logprobs_dev) {
                    const size_t nrows = static_cast<size_t>(B * qlen);
                    h_chosen_lp.resize(nrows, 0.0f);
                    (void)hipMemcpyAsync(h_chosen_lp.data(), eng.ctx_.arena[root].chosen_logprobs_dev,
                                         nrows * sizeof(float), hipMemcpyDeviceToHost, dec_st0);
                    if (max_top_k > 0 && eng.ctx_.arena[root].top_logprob_ids_dev &&
                        eng.ctx_.arena[root].top_logprob_vals_dev) {
                        const size_t tn = nrows * static_cast<size_t>(max_top_k);
                        h_top_ids.resize(tn, -1);
                        h_top_vals.resize(tn, 0.0f);
                        (void)hipMemcpyAsync(h_top_ids.data(), eng.ctx_.arena[root].top_logprob_ids_dev,
                                             tn * sizeof(int32_t), hipMemcpyDeviceToHost, dec_st0);
                        (void)hipMemcpyAsync(h_top_vals.data(), eng.ctx_.arena[root].top_logprob_vals_dev,
                                             tn * sizeof(float), hipMemcpyDeviceToHost, dec_st0);
                    }
                }
                (void)hipStreamSynchronize(dec_st0);
            }
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            last_step_ms.store(ms, std::memory_order_relaxed);
            sum_step_ms.store(sum_step_ms.load(std::memory_order_relaxed) + ms, std::memory_order_relaxed);
            step_count.fetch_add(1, std::memory_order_relaxed);

            eng.broadcast_stage_control_from_last(0, /*include_step_meta=*/false, use_dec_st);

            for (int m = 0; m < M; ++m) {
                const size_t slot_ring = static_cast<size_t>((m + 1) & (kRingDepth - 1));
                const int32_t* mb_drafts =
                    (draft_k > 0 && eng.ctx_.arena[root].pinned_mb_drafts)
                        ? (eng.ctx_.arena[root].pinned_mb_drafts + static_cast<size_t>(m) * mb_draft_stride)
                        : nullptr;
                drain_batch_results(
                    mbs[static_cast<size_t>(m)].slot_ids, slot_ring, mb_drafts, ms,
                    h_chosen_lp.empty() ? nullptr : h_chosen_lp.data(),
                    h_top_ids.empty() ? nullptr : h_top_ids.data(),
                    h_top_vals.empty() ? nullptr : h_top_vals.data(),
                    max_top_k, nullptr);
            }
            return;
        }

        // --------------------------------------------------------------------
        // Pure-TP Fast Path (pp_size == 1, Unified HIPGraph + Eager Grammar/Logprobs)
        // --------------------------------------------------------------------
        std::vector<int32_t> h_rslots(static_cast<size_t>(B));
        std::vector<int32_t> h_ids(static_cast<size_t>(B * qlen), 0);
        std::vector<int64_t> h_pos(static_cast<size_t>(B * qlen), 0);
        std::vector<int64_t> h_kv(static_cast<size_t>(B * qlen), -1);
        std::vector<int32_t> h_treq(static_cast<size_t>(B * qlen), 0);
        std::vector<int64_t> h_deltas(static_cast<size_t>(B * qlen), 0);
        std::vector<int64_t> h_mtp_deltas(static_cast<size_t>(B), 0);
        std::vector<int32_t> h_lora_slots;
        if (any_lora) h_lora_slots.assign(static_cast<size_t>(B * qlen), -1);

        for (int r = 0; r < B; ++r) {
            const auto& sl = slots[static_cast<size_t>(dec_slots[static_cast<size_t>(r)])];
            h_rslots[static_cast<size_t>(r)] = sl.slot_id;
            const int64_t r_delta = sl.has_mrope ? sl.rope_delta : 0;
            h_mtp_deltas[static_cast<size_t>(r)] = r_delta;
            h_ids[static_cast<size_t>(r * qlen)] = sl.next_anchor;
            if (use_ngram) {
                const int got = ngram_proposed_per_slot[static_cast<size_t>(r)];
                for (int dk = 0; dk < verify_k; ++dk) {
                    h_ids[static_cast<size_t>(r * qlen + 1 + dk)] =
                        (dk < got) ? ngram_drafts[static_cast<size_t>(r)][static_cast<size_t>(dk)] : 0;
                }
            } else {
                for (int dk = 0; dk < verify_k; ++dk) {
                    h_ids[static_cast<size_t>(r * qlen + 1 + dk)] = sl.pending_drafts[dk];
                }
            }
            for (int j = 0; j < qlen; ++j) {
                h_pos[static_cast<size_t>(r * qlen + j)]    = static_cast<int64_t>(sl.cur_seq_len + j);
                h_kv[static_cast<size_t>(r * qlen + j)]     = eng.kv_pool_.phys_kv_slot(sl.slot_id, sl.cur_seq_len + j);
                h_treq[static_cast<size_t>(r * qlen + j)]   = sl.slot_id;
                h_deltas[static_cast<size_t>(r * qlen + j)] = r_delta;
                if (any_lora) h_lora_slots[static_cast<size_t>(r * qlen + j)] = sl.lora_slot_id;
            }
        }

        const uint64_t zero64 = 0ULL;
        eng.ctx_.parallel_for_ranks([&](int rank) {
            auto& ar = eng.ctx_.arena[rank];
            const hipStream_t st = eng.ctx_.decode_stream(rank, use_dec_st);
            (void)hipMemcpyAsync(ar.step_req_slots, h_rslots.data(),
                                 h_rslots.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(ar.step_input_ids, h_ids.data(),
                                 h_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(ar.step_positions, h_pos.data(),
                                 h_pos.size() * sizeof(int64_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(ar.step_kv_slots, h_kv.data(),
                                 h_kv.size() * sizeof(int64_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(ar.step_tok_req_slot, h_treq.data(),
                                 h_treq.size() * sizeof(int32_t), hipMemcpyHostToDevice, st);
            if (any_mrope) {
                (void)hipMemcpyAsync(ar.step_rope_delta_dev, h_deltas.data(),
                                     h_deltas.size() * sizeof(int64_t), hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(ar.mtp_rope_delta_dev, h_mtp_deltas.data(),
                                     h_mtp_deltas.size() * sizeof(int64_t), hipMemcpyHostToDevice, st);
            }
            if (any_lora) {
                eng.lora_mgr_.upload_step_token_slots(rank, h_lora_slots.data(), B * qlen, st);
            }
            (void)hipMemcpyAsync(ar.dev_ring_seq, &zero64, sizeof(uint64_t), hipMemcpyHostToDevice, st);
            if (rank == root) {
                *ar.pinned_ring_seq  = 0ULL;
                *ar.device_stop_flag = 0u;
            }
        });

        if (eng.arch_->needs_host_step_prep()) {
            eng.arch_->prepare_host_step(eng.ctx_, h_ids.data(), h_pos.data(),
                                         h_treq.data(), B * qlen, use_dec_st);
        }

        const auto t0 = std::chrono::steady_clock::now();
        const int max_step_ctx = compute_max_step_ctx(max_c, verify_k);
        const int sparse_mode  = compute_sparse_mode(
            eng.arch_->capabilities(), eng.ctx_.cfg.enable_short_bypass, max_step_ctx);

        UnifiedGraphKey gkey{};
        gkey.num_reqs         = B;
        gkey.spec_k           = verify_k;
        gkey.sparse_mode      = sparse_mode;
        gkey.use_rope_delta   = any_mrope;
        gkey.stochastic_mode  = any_full_logits;
        gkey.track_a_cumask   = eng.ctx_.track_a_streams_ready;
        gkey.pp_stage         = -1;
        gkey.apply_logit_bias = any_logit_bias;
        gkey.skip_spec_draft  = use_ngram;
        gkey.has_lora         = any_lora;

        bool ran_graph = false;
        if (allow_graph) {
            ran_graph = eng.graphs_.launch_or_capture(eng.ctx_, gkey, [&](int rank) {
                eng.run_decode_verify_step_rank(rank, B, verify_k, max_step_ctx,
                                                any_full_logits, any_mrope, true, nullptr, &extras);
            });
        }
        if (!ran_graph) {
            eng.ctx_.parallel_for_ranks([&](int rank) {
                eng.run_decode_verify_step_rank(rank, B, verify_k, max_step_ctx,
                                                any_full_logits, any_mrope, false, nullptr, &extras);
            });
        }

        while (__atomic_load_n(eng.ctx_.arena[root].pinned_ring_seq, __ATOMIC_ACQUIRE) < 1ULL) {
            std::this_thread::yield();
        }
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        last_step_ms.store(ms, std::memory_order_relaxed);
        sum_step_ms.store(sum_step_ms.load(std::memory_order_relaxed) + ms, std::memory_order_relaxed);
        step_count.fetch_add(1, std::memory_order_relaxed);

        // Read back newly proposed drafts (if !use_ngram && draft_k > 0) and exact logprobs (if any_logprobs)
        std::vector<int32_t> h_drafts;
        std::vector<float>   h_chosen_lp;
        std::vector<int32_t> h_top_ids;
        std::vector<float>   h_top_vals;
        if ((!use_ngram && draft_k > 0) || any_logprobs) {
            (void)hipSetDevice(eng.ctx_.cfg.device_ids[static_cast<size_t>(root)]);
            const hipStream_t dec_st0 = eng.ctx_.decode_stream(root, use_dec_st);
            if (!use_ngram && draft_k > 0) {
                h_drafts.resize(static_cast<size_t>(B * draft_k));
                (void)hipMemcpyAsync(h_drafts.data(), eng.ctx_.arena[root].draft_tokens,
                                     h_drafts.size() * sizeof(int32_t), hipMemcpyDeviceToHost,
                                     dec_st0);
            }
            if (any_logprobs && eng.ctx_.arena[root].chosen_logprobs_dev) {
                const size_t nrows = static_cast<size_t>(B * qlen);
                h_chosen_lp.resize(nrows, 0.0f);
                (void)hipMemcpyAsync(h_chosen_lp.data(), eng.ctx_.arena[root].chosen_logprobs_dev,
                                     nrows * sizeof(float), hipMemcpyDeviceToHost, dec_st0);
                if (max_top_k > 0 && eng.ctx_.arena[root].top_logprob_ids_dev &&
                    eng.ctx_.arena[root].top_logprob_vals_dev) {
                    const size_t tn = nrows * static_cast<size_t>(max_top_k);
                    h_top_ids.resize(tn, -1);
                    h_top_vals.resize(tn, 0.0f);
                    (void)hipMemcpyAsync(h_top_ids.data(), eng.ctx_.arena[root].top_logprob_ids_dev,
                                         tn * sizeof(int32_t), hipMemcpyDeviceToHost, dec_st0);
                    (void)hipMemcpyAsync(h_top_vals.data(), eng.ctx_.arena[root].top_logprob_vals_dev,
                                         tn * sizeof(float), hipMemcpyDeviceToHost, dec_st0);
                }
            }
            (void)hipStreamSynchronize(dec_st0);
        }

        // dev_ring_seq was reset to 0 -> 1 step increments it to 1 and publishes to ring_slot = (1 & 63) = 1!
        drain_batch_results(
            dec_slots, /*slot_ring=*/1ULL,
            (!use_ngram && draft_k > 0) ? h_drafts.data() : nullptr,
            ms,
            h_chosen_lp.empty() ? nullptr : h_chosen_lp.data(),
            h_top_ids.empty() ? nullptr : h_top_ids.data(),
            h_top_vals.empty() ? nullptr : h_top_vals.data(),
            max_top_k,
            use_ngram ? &ngram_proposed_per_slot : nullptr);
    }

    void loop() {
        bool bt_dirty = false;
        while (!stop_req.load(std::memory_order_acquire)) {
            admit_waiting_jobs(bt_dirty);
            const int active = count_active_slots();
            active_count.store(static_cast<uint64_t>(active), std::memory_order_relaxed);

            if (active == 0) {
                std::unique_lock<std::mutex> lk(mu);
                if (drain_req.load(std::memory_order_acquire) && waiting.empty()) {
                    break;
                }
                cv.wait(lk, [&]() {
                    return stop_req.load(std::memory_order_acquire) ||
                           drain_req.load(std::memory_order_acquire) ||
                           !waiting.empty();
                });
                continue;
            }

            // Interleave 1 prefill chunk + 1 decode batch step & feed dimensionless TBT controller!
            bool had_pf = false;
            bool had_dec = false;
            for (const auto& s : slots) {
                if (s.state == SlotState::kPrefill) had_pf = true;
                else if (s.state == SlotState::kDecode) had_dec = true;
            }
            if (had_pf && had_dec && eng.ctx_.cfg.adaptive_prefill_chunk) {
                const auto tc0 = std::chrono::steady_clock::now();
                step_one_prefill(bt_dirty);
                step_decode_batch(bt_dirty);
                const double cyc_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tc0).count();
                eng.mixed_planner_.observe_mixed_step(cyc_ms, 1, 1);
            } else {
                step_one_prefill(bt_dirty);
                step_decode_batch(bt_dirty);
                if (!had_pf && had_dec && eng.ctx_.cfg.adaptive_prefill_chunk) {
                    const double dec_ms = last_step_ms.load(std::memory_order_relaxed);
                    if (dec_ms > 0.0) eng.mixed_planner_.observe_pure_decode_step(dec_ms);
                }
            }
        }

        // Abort any in-flight active slots cleanly on hard shutdown so waiting futures NEVER throw broken_promise!
        for (auto& sl : slots) {
            if (sl.state != SlotState::kFree) {
                finish_slot(sl, FinishReason::kAborted);
            }
        }
        active_count.store(0ULL, std::memory_order_relaxed);
    }
};

void SybilaEngine::SchedulerDeleter::operator()(SchedulerImpl* p) const {
    delete p;
}

std::unique_ptr<SybilaEngine::SchedulerImpl, SybilaEngine::SchedulerDeleter>
SybilaEngine::create_scheduler(SybilaEngine& eng) {
    return std::unique_ptr<SchedulerImpl, SchedulerDeleter>(new SchedulerImpl(eng));
}

void SybilaEngine::start_scheduler() {
    if (scheduler_) scheduler_->start();
}

void SybilaEngine::stop_scheduler() {
    if (scheduler_) scheduler_->stop();
}

bool SybilaEngine::is_scheduler_running() const noexcept {
    return scheduler_ && scheduler_->is_running();
}

void SybilaEngine::drain_and_stop_scheduler() {
    if (scheduler_) scheduler_->drain_and_stop();
}

GenerateResult SybilaEngine::submit_and_wait(AsyncRequest req) {
    const int n_branches = std::clamp(req.n, 1, 8);
    if (!initialized_ || !scheduler_ ||
        sleep_level_.load(std::memory_order_acquire) != 0 ||
        sleep_draining_.load(std::memory_order_acquire)) {
        GenerateResult err;
        err.output_tokens.resize(static_cast<size_t>(n_branches));
        err.finish_reasons.assign(static_cast<size_t>(n_branches), FinishReason::kError);
        return err;
    }
    return scheduler_->submit_and_wait(std::move(req));
}

EngineMetrics SybilaEngine::metrics() const {
    EngineMetrics m{};
    const int sl_lvl           = sleep_level_.load(std::memory_order_acquire);
    m.sleep_level              = sl_lvl;
    m.ready                    = initialized_ && (sl_lvl == 0);
    m.boot_seconds             = boot_seconds_;
    m.kv_blocks_total          = static_cast<uint64_t>(kv_pool_.max_blocks());
    m.kv_blocks_used           = static_cast<uint64_t>(kv_pool_.used_blocks_count());
    m.cpu_arc_blocks_total     = shm_arc_.blocks_total();
    m.cpu_arc_blocks_used      = shm_arc_.blocks_used();
    m.kv_preemptions_total     = metrics_reg_.kv_preemptions_total.load(std::memory_order_relaxed);
    m.spec_draft_tokens_total  = metrics_reg_.spec_draft_tokens_total.load(std::memory_order_relaxed);
    m.spec_accepted_tokens_total = metrics_reg_.spec_accepted_tokens_total.load(std::memory_order_relaxed);
    if (scheduler_) {
        m.total_requests        = scheduler_->total_requests.load(std::memory_order_relaxed);
        m.active_requests       = scheduler_->active_count.load(std::memory_order_relaxed);
        m.total_prompt_tokens   = scheduler_->total_prompt_tokens.load(std::memory_order_relaxed);
        m.total_gen_tokens      = scheduler_->total_gen_tokens.load(std::memory_order_relaxed);
        m.prefix_cache_gpu_hits = scheduler_->gpu_prefix_hits.load(std::memory_order_relaxed);
        m.prefix_cache_cpu_hits = scheduler_->cpu_prefix_hits.load(std::memory_order_relaxed);
        m.last_step_ms          = scheduler_->last_step_ms.load(std::memory_order_relaxed);
        const uint64_t sc       = scheduler_->step_count.load(std::memory_order_relaxed);
        if (sc > 0) {
            m.avg_step_ms = scheduler_->sum_step_ms.load(std::memory_order_relaxed) / static_cast<double>(sc);
        }
        std::lock_guard<std::mutex> lk(scheduler_->mu);
        m.waiting_requests = static_cast<uint64_t>(scheduler_->waiting.size());
    }
    return m;
}

} // namespace sybila
