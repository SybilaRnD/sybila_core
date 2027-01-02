#include "sybila/config.hpp"
#include "sybila/mixed_batch.hpp"

#include <algorithm>
#include <cmath>

namespace sybila {

namespace {

inline bool is_finite_pos(double x) noexcept {
    return std::isfinite(x) && x > 0.0;
}

} // namespace

// ============================================================================
// MixedBatchPlanner Implementation
// ============================================================================

MixedBatchConfig MixedBatchPlanner::sanitize_config(const MixedBatchConfig& raw) noexcept {
    MixedBatchConfig c = raw;
    c.min_prefill_chunk = std::max(1, c.min_prefill_chunk);
    c.token_budget      = std::max(c.min_prefill_chunk, c.token_budget);
    c.max_prefill_chunk = std::max(c.token_budget, c.max_prefill_chunk);
    c.max_prompt_lp_chunk = std::clamp(c.max_prompt_lp_chunk, 1, 511);

    if (!std::isfinite(c.target_tbt_ratio) || c.target_tbt_ratio < 1.05) {
        c.target_tbt_ratio = 1.5;
    }
    if (!std::isfinite(c.ema_alpha) || c.ema_alpha <= 0.0 || c.ema_alpha > 1.0) {
        c.ema_alpha = 0.15;
    }
    if (!std::isfinite(c.shrink_factor) || c.shrink_factor <= 0.1 || c.shrink_factor >= 0.99) {
        c.shrink_factor = 0.75;
    }
    if (!std::isfinite(c.grow_factor) || c.grow_factor <= 1.01 || c.grow_factor > 2.0) {
        c.grow_factor = 1.15;
    }
    if (!std::isfinite(c.smooth_margin) || c.smooth_margin <= 0.1 || c.smooth_margin >= 1.0) {
        c.smooth_margin = 0.85;
    }
    c.grow_cooldown_steps = std::max(1, c.grow_cooldown_steps);
    return c;
}

MixedBatchPlanner::MixedBatchPlanner() {
    configure(MixedBatchConfig{});
}

MixedBatchPlanner::MixedBatchPlanner(const MixedBatchConfig& cfg) {
    configure(cfg);
}

void MixedBatchPlanner::configure(const MixedBatchConfig& cfg) noexcept {
    cfg_ = sanitize_config(cfg);
    reset_tbt_state();
}

void MixedBatchPlanner::reset_tbt_state() noexcept {
    ema_pure_decode_ms_ = 0.0;
    ema_mixed_step_ms_  = 0.0;
    last_tbt_ratio_     = 1.0;
    current_budget_     = cfg_.token_budget;
    smooth_streak_      = 0;
    pure_decode_obs_    = 0;
    mixed_step_obs_     = 0;
    shrink_events_      = 0;
    grow_events_        = 0;
}

MixedBatchTbtTelemetry MixedBatchPlanner::telemetry() const noexcept {
    MixedBatchTbtTelemetry t{};
    t.ema_pure_decode_ms = ema_pure_decode_ms_;
    t.ema_mixed_step_ms  = ema_mixed_step_ms_;
    t.last_tbt_ratio     = last_tbt_ratio_;
    t.current_budget     = current_budget_;
    t.pure_decode_obs    = pure_decode_obs_;
    t.mixed_step_obs     = mixed_step_obs_;
    t.shrink_events      = shrink_events_;
    t.grow_events        = grow_events_;
    return t;
}

int MixedBatchPlanner::select_prefill_index(const ActivePrefillSlotInfo* prefill_slots,
                                            int                          num_prefills) noexcept {
    int best = -1;
    for (int i = 0; i < num_prefills; ++i) {
        const auto& cand = prefill_slots[i];
        if (cand.slot_id < 0 || cand.remaining_prompt_toks <= 0) continue;
        if (best < 0) {
            best = i;
            continue;
        }
        const auto& cur = prefill_slots[best];
        // 1. Higher priority strictly wins (SLA fast-lane)
        if (cand.priority != cur.priority) {
            if (cand.priority > cur.priority) best = i;
            continue;
        }
        // 2. Shorter remaining prompt wins (interactive TTFT SLA)
        if (cand.remaining_prompt_toks != cur.remaining_prompt_toks) {
            if (cand.remaining_prompt_toks < cur.remaining_prompt_toks) best = i;
            continue;
        }
        // 3. Deterministic slot_id tie-break
        if (cand.slot_id < cur.slot_id) {
            best = i;
        }
    }
    return best;
}

MixedStepPlan MixedBatchPlanner::plan(const ActiveDecodeSlotInfo*  decode_slots,
                                      int                          num_decodes,
                                      const ActivePrefillSlotInfo* prefill_slots,
                                      int                          num_prefills,
                                      const MixedBatchRuntimeCaps& caps) const noexcept {
    MixedStepPlan out{};
    out.effective_token_budget = current_budget_;

    // Sum active decode tokens
    int valid_dec_slots = 0;
    int dec_tokens      = 0;
    if (decode_slots != nullptr && num_decodes > 0) {
        for (int i = 0; i < num_decodes; ++i) {
            if (decode_slots[i].slot_id < 0) continue;
            const int q = (decode_slots[i].qlen > 0) ? decode_slots[i].qlen : 1;
            ++valid_dec_slots;
            dec_tokens += q;
        }
    }
    out.decode_slot_count = valid_dec_slots;
    out.decode_tokens     = dec_tokens;

    // Fast-path zero-overhead bypass when no prefill is active!
    const int best_pf = (prefill_slots != nullptr && num_prefills > 0)
        ? select_prefill_index(prefill_slots, num_prefills)
        : -1;
    if (best_pf < 0) {
        out.mode              = (valid_dec_slots > 0) ? MixedStepMode::kDecodeOnly : MixedStepMode::kIdle;
        out.total_step_tokens = dec_tokens;
        return out;
    }

    const auto& pf = prefill_slots[best_pf];
    out.prefill_slot_id     = pf.slot_id;
    out.prefill_input_index = best_pf;

    // Prompt-logprobs safety cap: <= min(cfg_.max_prompt_lp_chunk, max(1, max_dec_toks - 1))
    const int arena_lp_cap = (caps.max_dec_toks > 1)
        ? (caps.max_dec_toks - 1)
        : cfg_.max_prompt_lp_chunk;
    const int prompt_lp_cap = std::min(cfg_.max_prompt_lp_chunk, std::max(1, arena_lp_cap));

    auto apply_ckpt_and_lp_bounds = [&](int raw_chunk) noexcept -> int {
        int c = std::clamp(raw_chunk, 1, pf.remaining_prompt_toks);
        if (pf.want_prompt_lp && c > prompt_lp_cap) {
            c = prompt_lp_cap;
        }
        if (pf.next_prefix_ckpt > pf.prefill_pos) {
            const int dist_to_ckpt = pf.next_prefix_ckpt - pf.prefill_pos;
            if (dist_to_ckpt > 0 && dist_to_ckpt <= c) {
                c                    = dist_to_ckpt;
                out.hits_prefix_ckpt = true;
            }
        }
        return std::max(1, c);
    };

    // Case 1: Idle decode (no active decode slots) -> full max_prefill_chunk!
    if (valid_dec_slots == 0) {
        out.mode                   = MixedStepMode::kPrefillOnly;
        out.prefill_chunk_len      = apply_ckpt_and_lp_bounds(cfg_.max_prefill_chunk);
        out.total_step_tokens      = out.prefill_chunk_len;
        out.is_final_prefill_chunk = (out.prefill_chunk_len >= pf.remaining_prompt_toks);
        return out;
    }

    // Case 2: Concurrent decode + prefill -> check fusion compatibility & token budget!
    const int eff_budget = std::clamp(current_budget_, cfg_.min_prefill_chunk, cfg_.token_budget);
    const int room       = eff_budget - dec_tokens;

    MixedFallbackReason fb = MixedFallbackReason::kNone;
    if (!cfg_.enable_mixed_step) {
        fb = MixedFallbackReason::kDisabledByConfig;
    } else if (caps.supports_recurrent_state) {
        fb = MixedFallbackReason::kRecurrentArch;
    } else if (caps.is_pp_enabled) {
        fb = MixedFallbackReason::kPipelineParallel;
    } else if (caps.decode_hipgraph_active) {
        fb = MixedFallbackReason::kHipGraphLocked;
    } else if (pf.is_mm) {
        fb = MixedFallbackReason::kMultimodalPrefill;
    } else if (pf.want_prompt_lp) {
        fb = MixedFallbackReason::kPromptLogprobs;
    } else if (room <= 0 || (room < cfg_.min_prefill_chunk && pf.remaining_prompt_toks > room)) {
        fb = MixedFallbackReason::kBudgetExceeded;
    }

    if (fb == MixedFallbackReason::kNone) {
        // Fused single-step mixed forward pass: decode + prefill strictly fit in eff_budget!
        out.mode                    = MixedStepMode::kFusedMixed;
        out.fallback_reason         = MixedFallbackReason::kNone;
        out.can_fuse_in_single_step = true;
        out.interleave_small_chunk  = false;
        out.prefill_chunk_len       = apply_ckpt_and_lp_bounds(std::min(pf.remaining_prompt_toks, room));
        out.total_step_tokens       = dec_tokens + out.prefill_chunk_len;
        out.is_final_prefill_chunk  = (out.prefill_chunk_len >= pf.remaining_prompt_toks);
        return out;
    }

    // Interleaved bounded-chunk fallback: keeps Unified HIPGraph 100% active on decode
    // and guarantees recurrent committed_slot / MM / PP / prompt_logprobs invariance!
    out.mode                    = MixedStepMode::kInterleaveChunk;
    out.fallback_reason         = fb;
    out.can_fuse_in_single_step = false;
    out.interleave_small_chunk  = true;

    // Interleaved chunk stays bounded by `eff_budget - dec_tokens`, floored at `min_prefill_chunk`
    // so heavy decode never starves prefill progress.
    const int interleave_cap    = std::clamp(room, cfg_.min_prefill_chunk, eff_budget);
    out.prefill_chunk_len       = apply_ckpt_and_lp_bounds(std::min(pf.remaining_prompt_toks, interleave_cap));
    out.total_step_tokens       = out.prefill_chunk_len; // separate prefill step size
    out.is_final_prefill_chunk  = (out.prefill_chunk_len >= pf.remaining_prompt_toks);
    return out;
}

void MixedBatchPlanner::observe_pure_decode_step(double pure_decode_step_ms) noexcept {
    if (!is_finite_pos(pure_decode_step_ms)) return;
    if (pure_decode_obs_ == 0) {
        ema_pure_decode_ms_ = pure_decode_step_ms;
    } else {
        ema_pure_decode_ms_ =
            cfg_.ema_alpha * pure_decode_step_ms +
            (1.0 - cfg_.ema_alpha) * ema_pure_decode_ms_;
    }
    ++pure_decode_obs_;
}

void MixedBatchPlanner::observe_mixed_step(double observed_mixed_step_ms,
                                           int    prefill_tokens_used,
                                           int    decode_tokens_used) noexcept {
    if (!is_finite_pos(observed_mixed_step_ms)) return;
    if (prefill_tokens_used <= 0 || decode_tokens_used <= 0) return;

    if (mixed_step_obs_ == 0) {
        ema_mixed_step_ms_ = observed_mixed_step_ms;
    } else {
        ema_mixed_step_ms_ =
            cfg_.ema_alpha * observed_mixed_step_ms +
            (1.0 - cfg_.ema_alpha) * ema_mixed_step_ms_;
    }
    ++mixed_step_obs_;

    // Wait for at least one pure-decode baseline sample before adapting (dimensionless guard!)
    if (pure_decode_obs_ == 0 || !is_finite_pos(ema_pure_decode_ms_)) {
        return;
    }

    const double ratio = observed_mixed_step_ms / ema_pure_decode_ms_;
    if (!std::isfinite(ratio) || ratio <= 0.0) return;
    last_tbt_ratio_ = ratio;

    if (ratio > cfg_.target_tbt_ratio) {
        smooth_streak_ = 0;
        if (current_budget_ > cfg_.min_prefill_chunk) {
            // Damped proportional backoff: never harder than 0.5x per step, at least shrink_factor
            const double prop_scale = std::clamp(cfg_.target_tbt_ratio / ratio, 0.5, cfg_.shrink_factor);
            int next_b = static_cast<int>(std::floor(static_cast<double>(current_budget_) * prop_scale));
            if (next_b >= current_budget_) next_b = current_budget_ - 1;
            next_b = std::clamp(next_b, cfg_.min_prefill_chunk, cfg_.token_budget);
            if (next_b < current_budget_) {
                current_budget_ = next_b;
                ++shrink_events_;
            }
        }
        return;
    }

    const double smooth_thresh = cfg_.target_tbt_ratio * cfg_.smooth_margin;
    if (ratio <= smooth_thresh) {
        ++smooth_streak_;
        if (smooth_streak_ >= cfg_.grow_cooldown_steps) {
            smooth_streak_ = 0;
            if (current_budget_ < cfg_.token_budget) {
                const int min_step = std::max(1, (cfg_.token_budget - cfg_.min_prefill_chunk) / 16);
                int next_b = static_cast<int>(std::ceil(static_cast<double>(current_budget_) * cfg_.grow_factor));
                if (next_b < current_budget_ + min_step) next_b = current_budget_ + min_step;
                next_b = std::clamp(next_b, cfg_.min_prefill_chunk, cfg_.token_budget);
                if (next_b > current_budget_) {
                    current_budget_ = next_b;
                    ++grow_events_;
                }
            }
        }
    } else {
        // Inside hysteresis deadband [target * smooth_margin, target]: hold steady
        smooth_streak_ = 0;
    }
}

// ============================================================================
// MixedBatchPacking Implementation
// ============================================================================

bool MixedBatchPacking::pack(const PrefillPackInput* prefill,
                             const DecodePackInput*  decodes,
                             int                     num_decodes,
                             MixedPackedBatch&       out,
                             KvSlotFn                kv_fn,
                             const void*             kv_ctx)
{
    out.clear();

    const bool has_prefill = (prefill != nullptr && prefill->chunk_len > 0);
    if (has_prefill) {
        if (prefill->req_slot < 0 || prefill->start_pos < 0 || prefill->tokens == nullptr) {
            return false;
        }
    }

    if (num_decodes < 0) return false;
    if (num_decodes > 0 && decodes == nullptr) return false;

    int decode_tok_sum = 0;
    for (int r = 0; r < num_decodes; ++r) {
        const auto& d = decodes[r];
        if (d.req_slot < 0 || d.cur_seq_len < 0 || d.qlen <= 0 || d.tokens == nullptr) {
            return false;
        }
        decode_tok_sum += d.qlen;
    }

    const int pf_len    = has_prefill ? prefill->chunk_len : 0;
    const int tot_toks  = pf_len + decode_tok_sum;
    const int tot_reqs  = (has_prefill ? 1 : 0) + num_decodes;

    if (tot_toks == 0) {
        return true;
    }

    out.total_tokens       = tot_toks;
    out.num_reqs           = tot_reqs;
    out.prefill_tok_offset = has_prefill ? 0 : -1;
    out.prefill_tok_count  = pf_len;
    out.decode_tok_offset  = (num_decodes > 0) ? pf_len : -1;
    out.decode_tok_count   = decode_tok_sum;

    out.input_ids.reserve(static_cast<size_t>(tot_toks));
    out.positions.reserve(static_cast<size_t>(tot_toks));
    out.kv_slots.reserve(static_cast<size_t>(tot_toks));
    out.tok_req_slot.reserve(static_cast<size_t>(tot_toks));
    out.req_slots.reserve(static_cast<size_t>(tot_reqs));
    out.q_start_loc.reserve(static_cast<size_t>(tot_reqs + 1));
    out.q_start_loc.push_back(0);

    int max_ctx = 0;

    // 1. Pack prefill chunk FIRST at [0 .. pf_len - 1]
    if (has_prefill) {
        out.req_slots.push_back(prefill->req_slot);
        for (int i = 0; i < pf_len; ++i) {
            const int pos = prefill->start_pos + i;
            out.input_ids.push_back(prefill->tokens[i]);
            out.positions.push_back(static_cast<int64_t>(pos));
            int64_t kvs = -1;
            if (prefill->kv_slots != nullptr) {
                kvs = prefill->kv_slots[i];
            } else if (kv_fn != nullptr) {
                kvs = kv_fn(kv_ctx, prefill->req_slot, pos);
            }
            out.kv_slots.push_back(kvs);
            out.tok_req_slot.push_back(prefill->req_slot);
        }
        out.q_start_loc.push_back(pf_len);
        const int pf_end = prefill->start_pos + pf_len;
        if (pf_end > max_ctx) max_ctx = pf_end;
    }

    // 2. Pack decode slots SECOND at [pf_len .. pf_len + decode_tok_sum - 1]
    if (num_decodes > 0) {
        out.decode_req_lm_start.reserve(static_cast<size_t>(num_decodes));
        out.decode_req_qlen.reserve(static_cast<size_t>(num_decodes));
        int cursor = pf_len;
        for (int r = 0; r < num_decodes; ++r) {
            const auto& d = decodes[r];
            out.req_slots.push_back(d.req_slot);
            for (int j = 0; j < d.qlen; ++j) {
                const int pos = d.cur_seq_len + j;
                out.input_ids.push_back(d.tokens[j]);
                out.positions.push_back(static_cast<int64_t>(pos));
                int64_t kvs = -1;
                if (d.kv_slots != nullptr) {
                    kvs = d.kv_slots[j];
                } else if (kv_fn != nullptr) {
                    kvs = kv_fn(kv_ctx, d.req_slot, pos);
                }
                out.kv_slots.push_back(kvs);
                out.tok_req_slot.push_back(d.req_slot);
            }
            cursor += d.qlen;
            out.q_start_loc.push_back(cursor);
            const int dec_ctx = compute_max_step_ctx(d.cur_seq_len, (d.qlen > 1) ? (d.qlen - 1) : 0);
            if (dec_ctx > max_ctx) max_ctx = dec_ctx;
        }
    }

    out.max_ctx_len = max_ctx;

    // 3. Compute zero-gather contiguous LM-head window & exact output row indices!
    if (has_prefill && prefill->want_prompt_lp) {
        // Prompt logprobs requires all prefill rows [0 .. pf_len - 1] (+ any decode rows after)
        out.lm_head_tok_offset   = 0;
        out.lm_head_num_toks     = pf_len + decode_tok_sum;
        out.prefill_lm_out_row   = prefill->is_final_chunk ? (pf_len - 1) : -1;
        out.decode_lm_out_offset = (num_decodes > 0) ? pf_len : -1;
    } else if (has_prefill && prefill->is_final_chunk) {
        // Final prefill token [pf_len - 1] immediately precedes decode tokens [pf_len ..]!
        out.lm_head_tok_offset   = pf_len - 1;
        out.lm_head_num_toks     = 1 + decode_tok_sum;
        out.prefill_lm_out_row   = 0;
        out.decode_lm_out_offset = (num_decodes > 0) ? 1 : -1;
    } else if (num_decodes > 0) {
        // Non-final prefill + decode OR decode-only: LM head runs on decode tokens [pf_len ..] only!
        out.lm_head_tok_offset   = pf_len;
        out.lm_head_num_toks     = decode_tok_sum;
        out.prefill_lm_out_row   = -1;
        out.decode_lm_out_offset = 0;
    } else {
        // Non-final prefill-only without prompt_logprobs: zero LM-head rows needed!
        out.lm_head_tok_offset   = 0;
        out.lm_head_num_toks     = 0;
        out.prefill_lm_out_row   = -1;
        out.decode_lm_out_offset = -1;
    }

    if (out.lm_head_num_toks > 0) {
        out.lm_row_to_tok_idx.resize(static_cast<size_t>(out.lm_head_num_toks));
        for (int i = 0; i < out.lm_head_num_toks; ++i) {
            out.lm_row_to_tok_idx[static_cast<size_t>(i)] = out.lm_head_tok_offset + i;
        }
    }

    if (num_decodes > 0) {
        int lm_cur = out.decode_lm_out_offset;
        for (int r = 0; r < num_decodes; ++r) {
            out.decode_req_lm_start.push_back(lm_cur);
            out.decode_req_qlen.push_back(decodes[r].qlen);
            lm_cur += decodes[r].qlen;
        }
    }

    return true;
}

} // namespace sybila
