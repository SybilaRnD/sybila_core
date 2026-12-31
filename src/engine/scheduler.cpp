#include "sybila/engine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <future>
#include <mutex>
#include <thread>
#include <vector>

namespace sybila {

namespace {

inline int64_t phys_kv_slot(const PagedKvPool& pool, int req_slot, int pos) noexcept {
    const int bs = pool.block_size();
    const int lb = pos / bs;
    const int lo = pos % bs;
    const int32_t pb = pool.block_at(req_slot, lb);
    if (pb < 0) return -1;
    return static_cast<int64_t>(pb) * static_cast<int64_t>(bs) + static_cast<int64_t>(lo);
}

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

} // namespace

// ============================================================================
// Iteration-Level Continuous Batching Scheduler (SybilaEngine::SchedulerImpl)
// Baked-in fixes:
//   - Zero un-admittable waiting req LRU thrashing (can_admit checked BEFORE evict!)
//   - Permanent req_slot keying for draft_probs_f32 / penalties / sampling_descs (Audit D3!)
//   - Round-robin multimodal slot admission (Audit Q10: zero concurrent MM starvation!)
//   - 2*K sparse horizon + 2*qlen tight-KV headroom (Audit Q9!)
//   - Accurate FinishReason::kStop vs FinishReason::kLength (Audit Q11!)
// ============================================================================

struct SybilaEngine::SchedulerImpl {
    enum class SlotState : uint8_t { kFree = 0, kPrefill = 1, kDecode = 2 };

    struct PendingJob {
        AsyncRequest                req;
        std::promise<GenerateResult> promise;
        std::chrono::steady_clock::time_point t_submit;
    };

    struct ActiveSlot {
        int          slot_id        = -1;
        SlotState    state          = SlotState::kFree;
        std::vector<int32_t> prompt;
        int          max_new_tokens = 256;
        bool         stop_on_eos    = true;
        int          sys_anchor_len = 0;
        SamplingParams sampling;
        uint64_t     effective_seed = 0ULL;
        uint64_t     rng_step       = 0ULL;
        TokenCallback on_token;
        MultimodalInput mm;
        bool         is_mm          = false;
        bool         has_mrope      = false;
        int64_t      rope_delta     = 0;

        int          hit_entry_idx  = -1;
        int          prefill_pos    = 0;
        int32_t      committed_slot = 0;
        std::vector<int> ckpts;
        size_t       ckpt_idx       = 0;
        int          cur_seq_len    = 0;
        int32_t      next_anchor    = 0;
        bool         drafts_ready   = false;
        int32_t      pending_drafts[kMaxSpecK] = {};

        std::chrono::steady_clock::time_point t_submit;
        std::chrono::steady_clock::time_point t_decode_start;
        GenerateResult res;
        std::promise<GenerateResult> promise;

        void reset(int id) {
            slot_id        = id;
            state          = SlotState::kFree;
            prompt.clear();
            max_new_tokens = 256;
            stop_on_eos    = true;
            sys_anchor_len = 0;
            sampling       = SamplingParams{};
            effective_seed = 0ULL;
            rng_step       = 0ULL;
            on_token       = nullptr;
            mm             = MultimodalInput{};
            is_mm          = false;
            has_mrope      = false;
            rope_delta     = 0;
            hit_entry_idx  = -1;
            prefill_pos    = 0;
            committed_slot = 0;
            ckpts.clear();
            ckpt_idx       = 0;
            cur_seq_len    = 0;
            next_anchor    = 0;
            drafts_ready   = false;
            std::memset(pending_drafts, 0, sizeof(pending_drafts));
            res            = GenerateResult{};
        }
    };

    SybilaEngine& eng;
    std::mutex              mu;
    std::condition_variable cv;
    std::deque<PendingJob>  waiting;
    std::vector<ActiveSlot> slots;
    std::atomic<bool>       running{false};
    std::atomic<bool>       stop_req{false};
    std::thread             worker;
    int                     mm_rr_cursor = 0; // Round-robin multimodal prefill cursor (Audit Q10!)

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

    void start() {
        bool expected = false;
        if (!running.compare_exchange_strong(expected, true)) return;
        stop_req.store(false, std::memory_order_release);
        worker = std::thread(&SchedulerImpl::loop, this);
    }

    void stop() {
        if (!running.load(std::memory_order_acquire)) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop_req.store(true, std::memory_order_release);
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
        running.store(false, std::memory_order_release);

        // Drain any unstarted waiting jobs cleanly on shutdown
        std::lock_guard<std::mutex> lk(mu);
        while (!waiting.empty()) {
            PendingJob j = std::move(waiting.front());
            waiting.pop_front();
            GenerateResult aborted;
            aborted.output_tokens.resize(1);
            aborted.finish_reasons.assign(1, FinishReason::kAborted);
            j.promise.set_value(std::move(aborted));
        }
    }

    GenerateResult submit_and_wait(AsyncRequest req) {
        if (stop_req.load(std::memory_order_acquire)) {
            GenerateResult aborted;
            aborted.output_tokens.resize(1);
            aborted.finish_reasons.assign(1, FinishReason::kAborted);
            return aborted;
        }
        if (!running.load(std::memory_order_acquire)) start();
        std::promise<GenerateResult> prom;
        std::future<GenerateResult> fut = prom.get_future();
        {
            std::lock_guard<std::mutex> lk(mu);
            if (stop_req.load(std::memory_order_acquire)) {
                GenerateResult aborted;
                aborted.output_tokens.resize(1);
                aborted.finish_reasons.assign(1, FinishReason::kAborted);
                return aborted;
            }
            waiting.push_back(PendingJob{
                std::move(req), std::move(prom), std::chrono::steady_clock::now()
            });
            total_requests.fetch_add(1, std::memory_order_relaxed);
        }
        cv.notify_one();
        return fut.get();
    }

    void finish_slot(ActiveSlot& sl, FinishReason reason) {
        const auto now = std::chrono::steady_clock::now();
        if (sl.res.finish_reasons.empty()) sl.res.finish_reasons.push_back(reason);
        else sl.res.finish_reasons[0] = reason;

        if (!sl.res.output_tokens.empty() && sl.res.output_tokens[0].size() > 1) {
            sl.res.decode_ms =
                std::chrono::duration<double, std::milli>(now - sl.t_decode_start).count();
            if (sl.res.decode_ms > 0.0) {
                sl.res.decode_tok_s =
                    static_cast<double>(sl.res.output_tokens[0].size() - 1) * 1000.0 / sl.res.decode_ms;
                sl.res.per_user_tok_s = sl.res.decode_tok_s;
            }
        }
        eng.kv_pool_.release_slot_blocks(sl.slot_id);
        auto prom = std::move(sl.promise);
        auto out  = std::move(sl.res);
        sl.reset(sl.slot_id);
        prom.set_value(std::move(out));
    }

    int count_active_slots() const noexcept {
        int c = 0;
        for (const auto& sl : slots) {
            if (sl.state != SlotState::kFree) ++c;
        }
        return c;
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
            {
                std::lock_guard<std::mutex> lk(mu);
                if (waiting.empty()) break;

                const auto& front = waiting.front().req;
                const int P = std::max(1, std::min(static_cast<int>(front.prompt.size()),
                                                   eng.ctx_.cfg.max_seq_len - 1));

                // Peek PrefixCache WITHOUT modifying or evicting anything!
                if (eng.prefix_cache_.capacity() > 0 && !front.prompt.empty()) {
                    const std::vector<ImageHashSpan> empty_spans;
                    const auto& spans = (!front.mm.empty()) ? front.mm.image_spans : empty_spans;
                    const Digest256* fb_tag = (!front.mm.empty() && spans.empty() && !is_zero_digest256(front.mm.mm_tag))
                        ? &front.mm.mm_tag : nullptr;
                    pre_hit = eng.prefix_cache_.lookup(front.prompt, spans, fb_tag, false);
                }

                // Exact zero-thrash KV admission check BEFORE popping or evicting!
                const int shared_blks = static_cast<int>(pre_hit.full_blocks.size());
                const int min_need = std::max(
                    1, eng.kv_pool_.blocks_needed_for_len(
                           std::min(eng.ctx_.cfg.max_seq_len, P + 2 * (K + 1))) - shared_blks);
                const int evictable = eng.prefix_cache_.count_evictable_blocks(eng.kv_pool_, pre_hit.entry_idx);

                if (!eng.kv_pool_.can_admit(min_need, evictable)) {
                    if (count_active_slots() == 0) {
                        // Even with empty batch, prompt cannot fit -> fail cleanly without thrashing!
                        PendingJob bad = std::move(waiting.front());
                        waiting.pop_front();
                        GenerateResult err_res;
                        err_res.output_tokens.resize(1);
                        err_res.finish_reasons.assign(1, FinishReason::kError);
                        bad.promise.set_value(std::move(err_res));
                        continue;
                    }
                    // Active requests hold blocks: wait without evicting ANY prefix cache entry!
                    break;
                }

                job = std::move(waiting.front());
                waiting.pop_front();
                have_job = true;
            }
            if (!have_job) break;

            auto& sl = slots[static_cast<size_t>(free_slot)];
            sl.reset(free_slot);
            sl.state          = SlotState::kPrefill;
            sl.t_submit       = job.t_submit;
            sl.prompt         = std::move(job.req.prompt);
            if (sl.prompt.empty()) {
                sl.prompt.push_back(eng.ctx_.manifest.bos_token_id >= 0 ? eng.ctx_.manifest.bos_token_id : 1);
            }
            if (static_cast<int>(sl.prompt.size()) >= eng.ctx_.cfg.max_seq_len) {
                sl.prompt.resize(static_cast<size_t>(eng.ctx_.cfg.max_seq_len - 1));
            }
            sl.max_new_tokens = std::max(1, job.req.max_new_tokens);
            sl.stop_on_eos    = job.req.stop_on_eos;
            sl.sys_anchor_len = job.req.sys_anchor_len;
            sl.sampling       = std::move(job.req.sampling);
            sl.effective_seed = sl.sampling.has_seed ? sl.sampling.seed : next_sched_seed();
            sl.rng_step       = 0ULL;
            sl.on_token       = std::move(job.req.on_token);
            sl.mm             = std::move(job.req.mm);
            sl.is_mm          = !sl.mm.empty();
            sl.has_mrope      = (sl.is_mm && caps.supports_mrope && !sl.mm.mrope_pos_3d.empty());
            sl.rope_delta     = sl.has_mrope ? sl.mm.mrope_delta : 0;
            sl.promise        = std::move(job.promise);
            sl.res.output_tokens.assign(1, {});
            sl.res.finish_reasons.assign(1, FinishReason::kRunning);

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
            total_prompt_tokens.fetch_add(static_cast<uint64_t>(P), std::memory_order_relaxed);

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
                    sl.res.prefix_cache_hit_tokens = pre_hit.effective_hit_toks;
                    if (pre_hit.effective_hit_toks > 0) {
                        gpu_prefix_hits.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    sl.hit_entry_idx = -1;
                    sl.prefill_pos   = 0;
                    sl.res.prefix_cache_hit_tokens = 0;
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

            sl.ckpts    = eng.prefix_cache_.compute_checkpoint_lengths(P, sl.sys_anchor_len);
            sl.ckpt_idx = 0;

            // Upload permanent req_slot sampling metadata & penalty tables on Rank 0!
            eng.reset_slot_penalties(free_slot);
            if (sl.sampling.has_penalties()) {
                eng.populate_prompt_seen_bits(free_slot, sl.prompt);
            }
            eng.upload_slot_sampling_desc(free_slot, sl.sampling, sl.effective_seed, 0ULL);
        }
    }

    // Run 1 chunk of prefill for one slot (round-robin across multimodal slots to avoid starvation!)
    void step_one_prefill(bool& bt_dirty) {
        std::vector<int> pf_slots;
        std::vector<int> mm_slots;
        for (int i = 0; i < static_cast<int>(slots.size()); ++i) {
            if (slots[static_cast<size_t>(i)].state == SlotState::kPrefill) {
                pf_slots.push_back(i);
                if (slots[static_cast<size_t>(i)].is_mm) mm_slots.push_back(i);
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

        const int P = static_cast<int>(sl.prompt.size());
        const int K = eng.ctx_.cfg.spec_k;
        const auto& caps = eng.arch_->capabilities();
        const int state_dim = (caps.mtp_state_dim > 0) ? caps.mtp_state_dim : eng.ctx_.manifest.hidden_size;

        while (sl.ckpt_idx < sl.ckpts.size() && sl.ckpts[sl.ckpt_idx] <= sl.prefill_pos) {
            ++sl.ckpt_idx;
        }
        int chunk_end = std::min(P, sl.prefill_pos + eng.ctx_.cfg.prefill_chunk_size);
        bool save_after = false;
        bool is_sys     = false;
        if (sl.ckpt_idx < sl.ckpts.size() && sl.ckpts[sl.ckpt_idx] <= chunk_end) {
            chunk_end = sl.ckpts[sl.ckpt_idx++];
            save_after = true;
            is_sys = (sl.sys_anchor_len > 0 && chunk_end <= sl.sys_anchor_len);
        }

        const int clen = chunk_end - sl.prefill_pos;
        const bool is_last = (chunk_end == P);
        const bool stoch_or_pen = !sl.sampling.is_pure_greedy();
        const bool do_mtp    = (K > 0 && caps.spec_mode == SpecMode::kMtp && eng.arch_->is_spec_loaded());
        const bool do_dspark = (K > 0 && caps.spec_mode == SpecMode::kDspark && eng.arch_->is_spec_loaded());
        if (is_last) sl.cur_seq_len = P;

        std::vector<int64_t> h_pos(static_cast<size_t>(clen));
        std::vector<int64_t> h_kv(static_cast<size_t>(clen));
        std::vector<int32_t> h_treq(static_cast<size_t>(clen), sl.slot_id);
        int32_t h_qsl[2] = {0, clen};
        for (int i = 0; i < clen; ++i) {
            h_pos[static_cast<size_t>(i)] = static_cast<int64_t>(sl.prefill_pos + i);
            h_kv[static_cast<size_t>(i)]  = phys_kv_slot(eng.kv_pool_, sl.slot_id, sl.prefill_pos + i);
        }

        const int pf_mode = (sl.prefill_pos == 0) ? 1 : 2;
        const int32_t next_cslot = (pf_mode == 1) ? 0 : (sl.committed_slot ^ 1);
        const int64_t bridge_pos = static_cast<int64_t>(sl.prefill_pos - 1);
        const int64_t bridge_kv  = (sl.prefill_pos > 0) ? phys_kv_slot(eng.kv_pool_, sl.slot_id, sl.prefill_pos - 1) : -1;
        const int     root       = eng.ctx_.last_stage_root();
        const int     last_s     = eng.ctx_.pp_size - 1;

        auto upload_pf_meta = [&](int rank) {
            auto& ar = eng.ctx_.arena[rank];
            const hipStream_t st = eng.ctx_.main_streams[rank];
            (void)hipMemcpyAsync(ar.step_input_ids, sl.prompt.data() + sl.prefill_pos,
                                 static_cast<size_t>(clen) * sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(ar.step_positions, h_pos.data(),
                                 static_cast<size_t>(clen) * sizeof(int64_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(ar.step_kv_slots, h_kv.data(),
                                 static_cast<size_t>(clen) * sizeof(int64_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(ar.step_tok_req_slot, h_treq.data(),
                                 static_cast<size_t>(clen) * sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(ar.step_req_slots, &sl.slot_id, sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(ar.step_q_start_loc, h_qsl, 2 * sizeof(int32_t), hipMemcpyHostToDevice, st);
            if (sl.is_mm) {
                (void)hipMemcpyAsync(ar.vis_embeds, sl.mm.visual_embeds_bf16.data(),
                                     sl.mm.visual_embeds_bf16.size() * sizeof(uint16_t),
                                     hipMemcpyHostToDevice, st);
                (void)hipMemcpyAsync(ar.vis_map, sl.mm.vis_map.data() + sl.prefill_pos,
                                     static_cast<size_t>(clen) * sizeof(int32_t), hipMemcpyHostToDevice, st);
                if (sl.has_mrope) {
                    (void)hipMemcpyAsync(ar.step_mrope_pos_3d,
                                         sl.mm.mrope_pos_3d.data() + static_cast<size_t>(sl.prefill_pos) * 3ULL,
                                         static_cast<size_t>(clen) * 3ULL * sizeof(int64_t),
                                         hipMemcpyHostToDevice, st);
                }
            }
        };

        auto run_pf_last_stage_tail = [&](int rank) {
            auto& ar = eng.ctx_.arena[rank];
            const hipStream_t st = eng.ctx_.main_streams[rank];
            const bool is_root   = (rank == root);

            if (is_last && stoch_or_pen) {
                sybila_xgmi_barrier(&eng.ctx_.xgmi_peers[rank], st);
                if (is_root) {
                    sybila_gather_logits_f32(&eng.ctx_.logits_peers, ar.full_logits_f32, 1, st);
                    sybila_apply_penalties_and_filter_probs(
                        ar.full_logits_f32, ar.sampling_argmax,
                        ar.prompt_seen_bits, ar.gen_token_counts,
                        ar.sampling_descs, ar.step_req_slots,
                        nullptr, 0, 0, 0, 1, 1, eng.ctx_.manifest.vocab_size, st);
                    sybila_sample_and_record_tokens(
                        ar.full_logits_f32, ar.sampling_argmax,
                        ar.sampling_descs, ar.step_req_slots,
                        ar.pred_tokens, nullptr, 0, kMaxSpecK,
                        ar.gen_token_counts, 1u, 1, eng.ctx_.manifest.vocab_size, st);
                    sybila_advance_rng_steps(ar.sampling_descs, ar.step_req_slots, 1, st);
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
                dargs.max_ctx_len             = chunk_end;
                dargs.preds_out_dev           = is_last ? ar.draft_tokens : nullptr;
                dargs.single_prefill_req_slot = sl.slot_id;
                dargs.output_full_logits      = (is_last && stoch_or_pen);
                dargs.select_mtp_k            = is_last ? K : 0;
                dargs.is_prefill              = true;
                eng.arch_->forward_mtp_rank(eng.ctx_, rank, dargs);
                if (is_last && stoch_or_pen && is_root) {
                    sybila_advance_rng_steps(ar.sampling_descs, ar.step_req_slots, 1, st);
                }
            }

            // Populate MTP KV & indexer caches for prompt positions [0 .. P-2] + save h[chunk_end - 1]!
            if (do_mtp) {
                const uint8_t* prev_h_s =
                    static_cast<const uint8_t*>(ar.prefill_prev_h) +
                    static_cast<size_t>(sl.slot_id) * static_cast<size_t>(state_dim) * sizeof(uint16_t);
                if (sl.prefill_pos > 0) {
                    (void)hipMemcpyAsync(ar.mtp_ext_ids, sl.prompt.data() + sl.prefill_pos,
                                         sizeof(int32_t), hipMemcpyHostToDevice, st);
                    (void)hipMemcpyAsync(ar.mtp_ext_pos, &bridge_pos,
                                         sizeof(int64_t), hipMemcpyHostToDevice, st);
                    (void)hipMemcpyAsync(ar.mtp_ext_kv_slots, &bridge_kv,
                                         sizeof(int64_t), hipMemcpyHostToDevice, st);
                    if (sl.is_mm) {
                        (void)hipMemcpyAsync(ar.vis_map, sl.mm.vis_map.data() + sl.prefill_pos,
                                             sizeof(int32_t), hipMemcpyHostToDevice, st);
                        if (sl.has_mrope) {
                            (void)hipMemcpyAsync(ar.step_mrope_pos_3d,
                                                 sl.mm.mrope_pos_3d.data() + static_cast<size_t>(sl.prefill_pos - 1) * 3ULL,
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
                    bargs.max_ctx_len             = sl.prefill_pos;
                    bargs.h_out_dev               = nullptr;
                    bargs.preds_out_dev           = nullptr;
                    bargs.use_mm_embeds           = sl.is_mm;
                    bargs.use_mrope               = sl.has_mrope;
                    bargs.use_rope_delta          = false;
                    bargs.single_prefill_req_slot = sl.slot_id;
                    bargs.is_prefill              = true;
                    eng.arch_->forward_mtp_rank(eng.ctx_, rank, bargs);
                }
                if (clen > 1) {
                    const int mtp_cnt = clen - 1;
                    (void)hipMemcpyAsync(ar.mtp_ext_ids, sl.prompt.data() + sl.prefill_pos + 1,
                                         static_cast<size_t>(mtp_cnt) * sizeof(int32_t),
                                         hipMemcpyHostToDevice, st);
                    if (sl.is_mm) {
                        (void)hipMemcpyAsync(ar.vis_map, sl.mm.vis_map.data() + sl.prefill_pos + 1,
                                             static_cast<size_t>(mtp_cnt) * sizeof(int32_t),
                                             hipMemcpyHostToDevice, st);
                        if (sl.has_mrope && sl.prefill_pos > 0) {
                            (void)hipMemcpyAsync(ar.step_mrope_pos_3d,
                                                 sl.mm.mrope_pos_3d.data() + static_cast<size_t>(sl.prefill_pos) * 3ULL,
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
                    cargs.max_ctx_len             = chunk_end - 1;
                    cargs.h_out_dev               = nullptr;
                    cargs.preds_out_dev           = nullptr;
                    cargs.use_mm_embeds           = sl.is_mm;
                    cargs.use_mrope               = sl.has_mrope;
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
            eng.arch_->prepare_host_step(eng.ctx_, sl.prompt.data() + sl.prefill_pos,
                                         h_pos.data(), h_treq.data(), clen, /*use_dec_streams=*/false);
        }

        if (!eng.ctx_.is_pp_enabled()) {
            eng.ctx_.parallel_for_ranks([&](int rank) {
                const hipStream_t st = eng.ctx_.main_streams[rank];
                upload_pf_meta(rank);

                TargetForwardArgs targs{};
                targs.num_reqs                = 1;
                targs.num_tokens              = clen;
                targs.qlen_uniform            = 0;
                targs.max_ctx_len             = chunk_end;
                targs.prefill_mode            = pf_mode;
                targs.capture_h_for_spec      = (do_mtp || do_dspark);
                targs.run_lm_head             = is_last;
                targs.lm_head_tok_offset      = is_last ? (clen - 1) : 0;
                targs.lm_head_num_toks        = is_last ? 1 : 0;
                targs.use_mm_embeds           = sl.is_mm;
                targs.use_mrope               = sl.has_mrope;
                targs.use_rope_delta          = false;
                targs.single_prefill_req_slot = sl.slot_id;
                targs.output_full_logits      = (is_last && stoch_or_pen);
                targs.graph_capture_mode      = false;
                targs.pp_stage                = 0;
                eng.arch_->forward_target_rank(eng.ctx_, rank, targs);

                run_pf_last_stage_tail(rank);

                // Flip GPU committed_slot[slot_id] to ping-pong output slot before prefix snapshot or next chunk!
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
                    targs.max_ctx_len             = chunk_end;
                    targs.prefill_mode            = pf_mode;
                    targs.capture_h_for_spec      = ((do_mtp || do_dspark) && is_last_st);
                    targs.run_lm_head             = (is_last && is_last_st);
                    targs.lm_head_tok_offset      = (is_last && is_last_st) ? (clen - 1) : 0;
                    targs.lm_head_num_toks        = (is_last && is_last_st) ? 1 : 0;
                    targs.use_mm_embeds           = sl.is_mm;
                    targs.use_mrope               = sl.has_mrope;
                    targs.use_rope_delta          = false;
                    targs.single_prefill_req_slot = sl.slot_id;
                    targs.output_full_logits      = (is_last && is_last_st && stoch_or_pen);
                    targs.graph_capture_mode      = false;
                    targs.pp_stage                = s;
                    targs.pp_in_dev               = (s > 0)       ? ar.pp_act_in  : nullptr;
                    targs.pp_out_dev              = (!is_last_st) ? ar.pp_act_out : nullptr;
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

        if (save_after && !is_last) {
            eng.snapshot_prefix_entry(sl.slot_id, chunk_end, is_sys, sl.prompt,
                                      sl.is_mm ? &sl.mm : nullptr, sl.hit_entry_idx);
        }

        sl.prefill_pos = chunk_end;
        if (!is_last) {
            // Sync all ranks before local stack/vector H2D buffers go out of scope (prevents async-DMA host UAF!)
            eng.ctx_.parallel_for_ranks([&](int rank) {
                (void)hipStreamSynchronize(eng.ctx_.main_streams[rank]);
            });
            return;
        }

        // Prefill finished: read first token from last_stage_root and sync ALL ranks before any finish_slot()!
        int32_t tok0 = 0;
        (void)hipSetDevice(eng.ctx_.cfg.device_ids[static_cast<size_t>(root)]);
        (void)hipMemcpyAsync(&tok0, eng.ctx_.arena[root].pred_tokens, sizeof(int32_t),
                             hipMemcpyDeviceToHost, eng.ctx_.main_streams[root]);
        eng.ctx_.parallel_for_ranks([&](int rank) {
            (void)hipStreamSynchronize(eng.ctx_.main_streams[rank]);
        });

        const auto now = std::chrono::steady_clock::now();
        sl.res.ttft_ms = std::chrono::duration<double, std::milli>(now - sl.t_submit).count();
        sl.t_decode_start = now;
        sl.cur_seq_len    = P;
        sl.next_anchor    = tok0;
        sl.res.output_tokens[0].push_back(tok0);
        sl.res.total_tokens += 1;
        total_gen_tokens.fetch_add(1, std::memory_order_relaxed);

        if (sl.on_token && !sl.on_token(0, tok0)) {
            finish_slot(sl, FinishReason::kAborted);
            return;
        }
        if (is_stop_tok(tok0, eng.ctx_.manifest, sl.sampling, sl.stop_on_eos)) {
            finish_slot(sl, FinishReason::kStop);
            return;
        }
        if (sl.max_new_tokens <= 1 || sl.cur_seq_len >= eng.ctx_.cfg.max_seq_len - 1) {
            finish_slot(sl, FinishReason::kLength);
            return;
        }

        // Preserve final ping-pong committed_slot and upload req_seq_lens=P on ALL ranks before kDecode!
        // Note: sl.committed_slot & sl.cur_seq_len live on persistent slot storage (never stack UAF).
        eng.ctx_.parallel_for_ranks([&](int rank) {
            const hipStream_t st = eng.ctx_.main_streams[rank];
            (void)hipMemcpyAsync(eng.arch_->committed_slot_dev(rank) + sl.slot_id,
                                 &sl.committed_slot, sizeof(int32_t), hipMemcpyHostToDevice, st);
            (void)hipMemcpyAsync(eng.arch_->req_seq_lens_dev(rank) + sl.slot_id,
                                 &sl.cur_seq_len, sizeof(int32_t), hipMemcpyHostToDevice, st);
        });

        // Seed initial K MTP draft tokens at position P - 1 on last_stage so sybila_server runs MTP-K from step 0!
        if (do_mtp) {
            const int     last_p     = std::max(0, P - 1);
            const int64_t seed_pos   = static_cast<int64_t>(last_p);
            const int64_t seed_kv    = phys_kv_slot(eng.kv_pool_, sl.slot_id, last_p);
            const int     vocab_size = eng.ctx_.manifest.vocab_size;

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
                    dargs.max_ctx_len             = compute_max_step_ctx(P, K);
                    dargs.h_out_dev               = ar.mtp_h_b;
                    dargs.preds_out_dev           = ar.mtp_step_preds;
                    dargs.use_mm_embeds           = false;
                    dargs.use_mrope               = (dk == 0 && sl.has_mrope);
                    dargs.use_rope_delta          = (dk > 0 && sl.has_mrope);
                    dargs.single_prefill_req_slot = sl.slot_id;
                    dargs.output_full_logits      = stoch_or_pen;
                    dargs.is_prefill              = false;
                    eng.arch_->forward_mtp_rank(eng.ctx_, rank, dargs);
                    std::swap(ar.mtp_cur_h, ar.mtp_h_b);

                    const int32_t* dk_preds = ar.mtp_step_preds;
                    if (stoch_or_pen) {
                        sybila_xgmi_barrier(&eng.ctx_.xgmi_peers[rank], st);
                        if (is_root) {
                            sybila_gather_logits_f32(&eng.ctx_.logits_peers, ar.full_logits_f32, 1, st);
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
                if (stoch_or_pen && is_root) {
                    sybila_advance_rng_steps(ar.sampling_descs, ar.step_req_slots, 1, st);
                }
            });
        }

        sl.state = SlotState::kDecode;
        if (do_mtp || do_dspark) {
            (void)hipSetDevice(eng.ctx_.cfg.device_ids[static_cast<size_t>(root)]);
            (void)hipMemcpyAsync(sl.pending_drafts, eng.ctx_.arena[root].draft_tokens,
                                 static_cast<size_t>(K) * sizeof(int32_t),
                                 hipMemcpyDeviceToHost, eng.ctx_.main_streams[root]);
            (void)hipStreamSynchronize(eng.ctx_.main_streams[root]);
            sl.drafts_ready = true;
        } else {
            sl.drafts_ready = false;
        }
    }

    // Run 1 decode batch step across all kDecode slots (supports mixed greedy + stochastic!)
    void step_decode_batch(bool& bt_dirty) {
        std::vector<int> dec_slots;
        bool any_stoch_or_pen = false;
        bool any_mrope        = false;
        int  max_c            = 0;

        for (int i = 0; i < static_cast<int>(slots.size()); ++i) {
            const auto& sl = slots[static_cast<size_t>(i)];
            if (sl.state != SlotState::kDecode) continue;
            dec_slots.push_back(i);
            if (!sl.sampling.is_pure_greedy()) any_stoch_or_pen = true;
            if (sl.has_mrope) any_mrope = true;
            if (sl.cur_seq_len > max_c) max_c = sl.cur_seq_len;
        }
        if (dec_slots.empty()) return;

        const int B = static_cast<int>(dec_slots.size());
        // Use K=0 on first step for freshly prefilled slots unless drafts_ready, else configured spec_k
        int eff_k = eng.ctx_.cfg.spec_k;
        for (int sid : dec_slots) {
            if (!slots[static_cast<size_t>(sid)].drafts_ready) {
                eff_k = 0;
                break;
            }
        }
        const int qlen = eff_k + 1;

        // Enforce tight-KV headroom (2 * qlen!) BEFORE launch
        for (int sid : dec_slots) {
            auto& sl = slots[static_cast<size_t>(sid)];
            const int target = compute_tight_kv_target_len(sl.cur_seq_len, eff_k, eng.ctx_.cfg.max_seq_len);
            const int before = eng.kv_pool_.slot_mapped_blocks(sid);
            if (!eng.ensure_req_kv_capacity(sid, target, sl.hit_entry_idx)) {
                finish_slot(sl, FinishReason::kError);
                return;
            }
            if (eng.kv_pool_.slot_mapped_blocks(sid) != before) bt_dirty = true;
        }
        if (bt_dirty) {
            eng.upload_block_tables();
            bt_dirty = false;
        }

        const int root = eng.ctx_.last_stage_root();
        const bool use_dec_st = eng.ctx_.cfg.enable_track_a_cumask && eng.ctx_.track_a_streams_ready;

        auto drain_batch_results = [&](const std::vector<int>& slot_ids,
                                       size_t slot_ring,
                                       const int32_t* drafts_ptr) {
            const int32_t* r_nacc = eng.ctx_.arena[root].pinned_ring_nacc +
                                    slot_ring * static_cast<size_t>(eng.ctx_.cfg.max_batch_size);
            const int32_t* r_toks = eng.ctx_.arena[root].pinned_ring_toks +
                                    slot_ring * static_cast<size_t>(eng.ctx_.cfg.max_batch_size) *
                                    static_cast<size_t>(kMaxSpecK + 1);
            const int nb = static_cast<int>(slot_ids.size());
            for (int r = 0; r < nb; ++r) {
                auto& sl = slots[static_cast<size_t>(slot_ids[static_cast<size_t>(r)])];
                const int nacc = std::clamp(r_nacc[r], 1, eff_k + 1);
                sl.cur_seq_len += nacc;
                sl.res.total_steps += 1;

                bool finished = false;
                FinishReason fr = FinishReason::kRunning;
                int32_t last_tok = sl.next_anchor;

                for (int j = 0; j < nacc; ++j) {
                    const int32_t tok = r_toks[static_cast<size_t>(r) * static_cast<size_t>(kMaxSpecK + 1) + j];
                    last_tok = tok;
                    sl.res.output_tokens[0].push_back(tok);
                    sl.res.total_tokens += 1;
                    total_gen_tokens.fetch_add(1, std::memory_order_relaxed);

                    if (sl.on_token && !sl.on_token(0, tok)) {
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
                    if (eff_k > 0 && drafts_ptr != nullptr) {
                        for (int dk = 0; dk < eff_k; ++dk) {
                            sl.pending_drafts[dk] = drafts_ptr[static_cast<size_t>(r * eff_k + dk)];
                        }
                        sl.drafts_ready = true;
                    }
                }
            }
        };

        // --------------------------------------------------------------------
        // Hybrid PP x TP Wave-Pipelined Micro-Batch Decode (pp_size > 1)!
        // Splits B requests into M = min(pp_size, B) disjoint micro-batches so
        // ALL pp_size stages saturate concurrently across waves (0 RAW/WAR hazard)!
        // --------------------------------------------------------------------
        if (eng.ctx_.is_pp_enabled()) {
            const int pp     = eng.ctx_.pp_size;
            const int last_s = pp - 1;
            const int M      = std::min(pp, B);

            struct MicroBatch {
                std::vector<int>     slot_ids;
                std::vector<int32_t> h_rslots;
                std::vector<int32_t> h_ids;
                std::vector<int64_t> h_pos;
                std::vector<int64_t> h_kv;
                std::vector<int32_t> h_treq;
                std::vector<int64_t> h_deltas;
                std::vector<int64_t> h_mtp_deltas;
                int     nb               = 0;
                int     max_step_ctx     = 0;
                int     sparse_mode      = 0;
                bool    any_stoch_or_pen = false;
                bool    any_mrope        = false;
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
                    if (!sl.sampling.is_pure_greedy()) mb.any_stoch_or_pen = true;
                    const int64_t r_delta = sl.has_mrope ? sl.rope_delta : 0;
                    if (sl.has_mrope) mb.any_mrope = true;
                    mb.h_mtp_deltas[static_cast<size_t>(r)] = r_delta;
                    if (sl.cur_seq_len > mb_max_c) mb_max_c = sl.cur_seq_len;
                    mb.h_ids[static_cast<size_t>(r * qlen)] = sl.next_anchor;
                    for (int dk = 0; dk < eff_k; ++dk) {
                        mb.h_ids[static_cast<size_t>(r * qlen + 1 + dk)] = sl.pending_drafts[dk];
                    }
                    for (int j = 0; j < qlen; ++j) {
                        mb.h_pos[static_cast<size_t>(r * qlen + j)]    = static_cast<int64_t>(sl.cur_seq_len + j);
                        mb.h_kv[static_cast<size_t>(r * qlen + j)]     = phys_kv_slot(eng.kv_pool_, sl.slot_id, sl.cur_seq_len + j);
                        mb.h_treq[static_cast<size_t>(r * qlen + j)]   = sl.slot_id;
                        mb.h_deltas[static_cast<size_t>(r * qlen + j)] = r_delta;
                    }
                }
                mb.max_step_ctx = compute_max_step_ctx(mb_max_c, eff_k);
                mb.sparse_mode  = compute_sparse_mode(
                    eng.arch_->capabilities(), eng.ctx_.cfg.enable_short_bypass, mb.max_step_ctx);
            }

            auto upload_mb_rank = [&](int rank, const MicroBatch& mb) {
                auto& ar = eng.ctx_.arena[rank];
                const hipStream_t st =
                    (use_dec_st && eng.ctx_.main_dec_streams[rank])
                        ? eng.ctx_.main_dec_streams[rank]
                        : eng.ctx_.main_streams[rank];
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
            };

            const bool use_graph = eng.ctx_.cfg.enable_hipgraph && !eng.ctx_.cfg.profile_stages;
            if (use_graph) {
                // Pre-capture any missing (stage, micro-batch) graphs OUTSIDE the parallel wave loop!
                for (int m = 0; m < M; ++m) {
                    const auto& mb = mbs[static_cast<size_t>(m)];
                    for (int s = 0; s < pp; ++s) {
                        UnifiedGraphKey gk{};
                        gk.num_reqs        = mb.nb;
                        gk.spec_k          = eff_k;
                        gk.sparse_mode     = mb.sparse_mode;
                        gk.use_rope_delta  = mb.any_mrope;
                        gk.stochastic_mode = mb.any_stoch_or_pen;
                        gk.track_a_cumask  = eng.ctx_.track_a_streams_ready;
                        gk.pp_stage        = s;
                        if (!eng.graphs_.get_exec_raw(gk, eng.ctx_.global_rank(s, 0))) {
                            if (eng.arch_->needs_host_step_prep()) {
                                eng.arch_->prepare_host_step(eng.ctx_, mb.h_ids.data(), mb.h_pos.data(),
                                                             mb.h_treq.data(), mb.nb * qlen, use_dec_st, s);
                            }
                            eng.ctx_.parallel_for_stage(s, [&](int rank) { upload_mb_rank(rank, mb); });
                            (void)eng.graphs_.ensure_captured(eng.ctx_, gk, [&](int rank) {
                                eng.run_decode_stage_rank(rank, s, mb.nb, eff_k, mb.max_step_ctx,
                                                          mb.any_stoch_or_pen, mb.any_mrope, true, nullptr);
                            });
                        }
                    }
                }
            }

            // Reset burst ring sequence to 0 on last_stage -> micro-batch m publishes to slot (m + 1) & 63!
            const uint64_t zero64 = 0ULL;
            eng.ctx_.parallel_for_stage(last_s, [&](int rank) {
                auto& ar = eng.ctx_.arena[rank];
                const hipStream_t st =
                    (use_dec_st && eng.ctx_.main_dec_streams[rank])
                        ? eng.ctx_.main_dec_streams[rank]
                        : eng.ctx_.main_streams[rank];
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
                // Launch ALL active stages for wave w concurrently across disjoint GPUs!
                eng.ctx_.parallel_for_ranks([&](int rank) {
                    const int s = eng.ctx_.stage_of(rank);
                    const int m = w - s;
                    if (m < 0 || m >= M) return;
                    const auto& mb = mbs[static_cast<size_t>(m)];
                    const hipStream_t st =
                        (use_dec_st && eng.ctx_.main_dec_streams[rank])
                            ? eng.ctx_.main_dec_streams[rank]
                            : eng.ctx_.main_streams[rank];

                    upload_mb_rank(rank, mb);

                    void* raw_exec = nullptr;
                    if (use_graph) {
                        UnifiedGraphKey gk{};
                        gk.num_reqs        = mb.nb;
                        gk.spec_k          = eff_k;
                        gk.sparse_mode     = mb.sparse_mode;
                        gk.use_rope_delta  = mb.any_mrope;
                        gk.stochastic_mode = mb.any_stoch_or_pen;
                        gk.track_a_cumask  = eng.ctx_.track_a_streams_ready;
                        gk.pp_stage        = s;
                        raw_exec = eng.graphs_.get_exec_raw(gk, rank);
                    }
                    if (raw_exec) {
                        (void)hipGraphLaunch(static_cast<hipGraphExec_t>(raw_exec), st);
                    } else {
                        eng.run_decode_stage_rank(rank, s, mb.nb, eff_k, mb.max_step_ctx,
                                                  mb.any_stoch_or_pen, mb.any_mrope, false, nullptr);
                    }

                    if (s == last_s && eff_k > 0 && rank == root && eng.ctx_.arena[root].pinned_mb_drafts) {
                        int32_t* dst_d = eng.ctx_.arena[root].pinned_mb_drafts +
                                         static_cast<size_t>(m) * mb_draft_stride;
                        (void)hipMemcpyAsync(dst_d, eng.ctx_.arena[root].draft_tokens,
                                             static_cast<size_t>(mb.nb * eff_k) * sizeof(int32_t),
                                             hipMemcpyDeviceToHost, st);
                    }
                    (void)hipEventRecord(eng.ctx_.pp_stage_done_ev[rank], st);
                });

                // Async GPU-side UVA P2P activation handoffs s -> s+1 (WAR-guarded by pp_stage_done_ev!)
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
            if (eff_k > 0) {
                (void)hipSetDevice(eng.ctx_.cfg.device_ids[static_cast<size_t>(root)]);
                const hipStream_t dec_st0 =
                    (use_dec_st && eng.ctx_.main_dec_streams[root])
                        ? eng.ctx_.main_dec_streams[root]
                        : eng.ctx_.main_streams[root];
                (void)hipStreamSynchronize(dec_st0);
            }
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            last_step_ms.store(ms, std::memory_order_relaxed);
            sum_step_ms.store(sum_step_ms.load(std::memory_order_relaxed) + ms, std::memory_order_relaxed);
            step_count.fetch_add(1, std::memory_order_relaxed);

            // Propagate updated committed_slot & req_seq_lens from last_stage -> stages 0..last_s-1!
            eng.broadcast_stage_control_from_last(0, /*include_step_meta=*/false, use_dec_st);

            for (int m = 0; m < M; ++m) {
                const size_t slot_ring = static_cast<size_t>((m + 1) & (kRingDepth - 1));
                const int32_t* mb_drafts =
                    (eff_k > 0 && eng.ctx_.arena[root].pinned_mb_drafts)
                        ? (eng.ctx_.arena[root].pinned_mb_drafts + static_cast<size_t>(m) * mb_draft_stride)
                        : nullptr;
                drain_batch_results(mbs[static_cast<size_t>(m)].slot_ids, slot_ring, mb_drafts);
            }
            return;
        }

        // --------------------------------------------------------------------
        // Pure-TP Fast Path (pp_size == 1, 100% untouched zero-overhead path!)
        // --------------------------------------------------------------------
        std::vector<int32_t> h_rslots(static_cast<size_t>(B));
        std::vector<int32_t> h_ids(static_cast<size_t>(B * qlen), 0);
        std::vector<int64_t> h_pos(static_cast<size_t>(B * qlen), 0);
        std::vector<int64_t> h_kv(static_cast<size_t>(B * qlen), -1);
        std::vector<int32_t> h_treq(static_cast<size_t>(B * qlen), 0);
        std::vector<int64_t> h_deltas(static_cast<size_t>(B * qlen), 0);
        std::vector<int64_t> h_mtp_deltas(static_cast<size_t>(B), 0);

        for (int r = 0; r < B; ++r) {
            const auto& sl = slots[static_cast<size_t>(dec_slots[static_cast<size_t>(r)])];
            h_rslots[static_cast<size_t>(r)] = sl.slot_id;
            const int64_t r_delta = sl.has_mrope ? sl.rope_delta : 0;
            h_mtp_deltas[static_cast<size_t>(r)] = r_delta;
            h_ids[static_cast<size_t>(r * qlen)] = sl.next_anchor;
            for (int dk = 0; dk < eff_k; ++dk) {
                h_ids[static_cast<size_t>(r * qlen + 1 + dk)] = sl.pending_drafts[dk];
            }
            for (int j = 0; j < qlen; ++j) {
                h_pos[static_cast<size_t>(r * qlen + j)]    = static_cast<int64_t>(sl.cur_seq_len + j);
                h_kv[static_cast<size_t>(r * qlen + j)]     = phys_kv_slot(eng.kv_pool_, sl.slot_id, sl.cur_seq_len + j);
                h_treq[static_cast<size_t>(r * qlen + j)]   = sl.slot_id;
                h_deltas[static_cast<size_t>(r * qlen + j)] = r_delta;
            }
        }

        const uint64_t zero64 = 0ULL;
        eng.ctx_.parallel_for_ranks([&](int rank) {
            auto& ar = eng.ctx_.arena[rank];
            const hipStream_t st =
                (use_dec_st && eng.ctx_.main_dec_streams[rank])
                    ? eng.ctx_.main_dec_streams[rank]
                    : eng.ctx_.main_streams[rank];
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
        const int max_step_ctx = compute_max_step_ctx(max_c, eff_k);
        const int sparse_mode  = compute_sparse_mode(
            eng.arch_->capabilities(), eng.ctx_.cfg.enable_short_bypass, max_step_ctx);

        UnifiedGraphKey gkey{};
        gkey.num_reqs        = B;
        gkey.spec_k          = eff_k;
        gkey.sparse_mode     = sparse_mode;
        gkey.use_rope_delta  = any_mrope;
        gkey.stochastic_mode = any_stoch_or_pen;
        gkey.track_a_cumask  = eng.ctx_.track_a_streams_ready;
        gkey.pp_stage        = -1;

        bool ran_graph = false;
        if (eng.ctx_.cfg.enable_hipgraph && !eng.ctx_.cfg.profile_stages) {
            ran_graph = eng.graphs_.launch_or_capture(eng.ctx_, gkey, [&](int rank) {
                eng.run_decode_verify_step_rank(rank, B, eff_k, max_step_ctx,
                                                any_stoch_or_pen, any_mrope, true, nullptr);
            });
        }
        if (!ran_graph) {
            eng.ctx_.parallel_for_ranks([&](int rank) {
                eng.run_decode_verify_step_rank(rank, B, eff_k, max_step_ctx,
                                                any_stoch_or_pen, any_mrope, false, nullptr);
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

        // Read back newly proposed drafts if spec_k > 0
        std::vector<int32_t> h_drafts;
        if (eff_k > 0) {
            h_drafts.resize(static_cast<size_t>(B * eff_k));
            (void)hipSetDevice(eng.ctx_.cfg.device_ids[static_cast<size_t>(root)]);
            const hipStream_t dec_st0 =
                (use_dec_st && eng.ctx_.main_dec_streams[root])
                    ? eng.ctx_.main_dec_streams[root]
                    : eng.ctx_.main_streams[root];
            (void)hipMemcpyAsync(h_drafts.data(), eng.ctx_.arena[root].draft_tokens,
                                 h_drafts.size() * sizeof(int32_t), hipMemcpyDeviceToHost,
                                 dec_st0);
            (void)hipStreamSynchronize(dec_st0);
        }

        // dev_ring_seq was reset to 0 -> 1 step increments it to 1 and publishes to ring_slot = (1 & 63) = 1!
        drain_batch_results(dec_slots, /*slot_ring=*/1ULL, eff_k > 0 ? h_drafts.data() : nullptr);
    }

    void loop() {
        bool bt_dirty = false;
        while (!stop_req.load(std::memory_order_acquire)) {
            admit_waiting_jobs(bt_dirty);
            const int active = count_active_slots();
            active_count.store(static_cast<uint64_t>(active), std::memory_order_relaxed);

            if (active == 0) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() {
                    return stop_req.load(std::memory_order_acquire) || !waiting.empty();
                });
                continue;
            }

            // Interleave 1 prefill chunk + 1 decode batch step for smooth TTFT & TBT!
            step_one_prefill(bt_dirty);
            step_decode_batch(bt_dirty);
        }

        // Abort any in-flight active slots cleanly on shutdown so waiting futures NEVER throw broken_promise!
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

GenerateResult SybilaEngine::submit_and_wait(AsyncRequest req) {
    if (!initialized_ || !scheduler_) {
        GenerateResult err;
        err.output_tokens.resize(1);
        err.finish_reasons.assign(1, FinishReason::kError);
        return err;
    }
    return scheduler_->submit_and_wait(std::move(req));
}

EngineMetrics SybilaEngine::metrics() const {
    EngineMetrics m{};
    m.ready               = initialized_;
    m.boot_seconds        = boot_seconds_;
    m.kv_blocks_total     = static_cast<uint64_t>(kv_pool_.max_blocks());
    m.kv_blocks_used      = static_cast<uint64_t>(kv_pool_.used_blocks_count());
    m.cpu_arc_blocks_total = shm_arc_.blocks_total();
    m.cpu_arc_blocks_used  = shm_arc_.blocks_used();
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
