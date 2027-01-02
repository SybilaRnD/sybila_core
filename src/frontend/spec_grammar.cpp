#include "sybila/spec_grammar.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace sybila::grammar {

namespace {

inline void fill_one_row_padded(const GrammarMatcher& matcher,
                                const VocabIndex&     vocab,
                                uint32_t*             dst_row,
                                int                   bitmask_words)
{
    if (!dst_row || bitmask_words <= 0) return;
    // Zero entire row first so any padded model vocab IDs >= vocab.vocab_size() stay masked out!
    std::memset(dst_row, 0, static_cast<size_t>(bitmask_words) * sizeof(uint32_t));
    const int fill_words = std::min(bitmask_words, vocab.num_words());
    if (fill_words > 0) {
        matcher.fill_token_bitmask(vocab, dst_row, fill_words);
    }
}

} // namespace

int SpecGrammarVerifier::probe_valid_draft_prefix(
    const GrammarMatcher&  base_matcher,
    const VocabIndex&      vocab,
    const int32_t*         pending_drafts,
    int                    max_draft_k,
    SpecGrammarStopReason* out_stop_reason,
    bool*                  out_end_terminated,
    int32_t*               out_first_invalid_token)
{
    auto finish = [&](int vk, SpecGrammarStopReason reason, bool term, int32_t bad_tok) -> int {
        if (out_stop_reason)         *out_stop_reason         = reason;
        if (out_end_terminated)      *out_end_terminated      = term;
        if (out_first_invalid_token) *out_first_invalid_token = bad_tok;
        return vk;
    };

    if (!base_matcher.is_valid() || !vocab.is_built()) {
        return finish(0, SpecGrammarStopReason::kInactive, false, -1);
    }

    if (base_matcher.is_terminated()) {
        return finish(0, SpecGrammarStopReason::kTerminated, true, -1);
    }

    if (!pending_drafts || max_draft_k <= 0) {
        return finish(0, SpecGrammarStopReason::kNoDrafts, false, -1);
    }

    // O(1) Copy-On-Write clone: base_matcher is NEVER mutated; first advance_token detaches once,
    // subsequent steps mutate probe in-place with zero extra heap allocations!
    GrammarMatcher probe = base_matcher;
    const int vocab_size = vocab.vocab_size();
    int valid_k = 0;

    for (int j = 0; j < max_draft_k; ++j) {
        const int32_t tok = pending_drafts[j];
        if (tok < 0 || tok >= vocab_size) {
            return finish(valid_k, SpecGrammarStopReason::kInvalidDraft, false, tok);
        }

        // Never speculate past an EOS draft token:
        //   - If matcher can_terminate() here, row `valid_k` ALREADY permits EOS as the bonus
        //     token in the same forward pass (zero wasted post-EOS forward row, zero KV pollution!).
        //   - If matcher cannot terminate here, EOS is strictly invalid (`kInvalidDraft`).
        if (vocab.is_eos(tok)) {
            const SpecGrammarStopReason r = probe.can_terminate()
                ? SpecGrammarStopReason::kEosDraft
                : SpecGrammarStopReason::kInvalidDraft;
            return finish(valid_k, r, false, tok);
        }

        if (!probe.advance_token(vocab, tok)) {
            return finish(valid_k, SpecGrammarStopReason::kInvalidDraft, false, tok);
        }

        ++valid_k;

        // If this non-EOS token completed the grammar with no further non-EOS transitions,
        // stop immediately: row `valid_k` forces EOS as the bonus token in the same step!
        if (probe.is_terminated()) {
            return finish(valid_k, SpecGrammarStopReason::kTerminated, true, -1);
        }
    }

    return finish(valid_k, SpecGrammarStopReason::kAllValid, probe.is_terminated(), -1);
}

int SpecGrammarVerifier::fill_per_position_bitmasks(
    const GrammarMatcher& base_matcher,
    const VocabIndex&     vocab,
    const int32_t*        pending_drafts,
    int                   verify_k,
    uint32_t*             dst_bitmasks,
    int                   bitmask_words)
{
    if (!base_matcher.is_valid() || !vocab.is_built() || !dst_bitmasks || bitmask_words <= 0) {
        return 0;
    }

    const int eff_k = (verify_k > 0 && pending_drafts != nullptr) ? verify_k : 0;

    // Row 0: mask at base_matcher (predicts token 0 / verifies draft[0])
    fill_one_row_padded(base_matcher, vocab, dst_bitmasks, bitmask_words);
    int rows_filled = 1;
    if (eff_k == 0) {
        return rows_filled;
    }

    // O(1) COW probe walks draft[0 .. eff_k-1] and fills row 1 .. eff_k
    GrammarMatcher probe = base_matcher;
    for (int j = 0; j < eff_k; ++j) {
        const int32_t tok = pending_drafts[j];
        if (tok < 0 || tok >= vocab.vocab_size() || vocab.is_eos(tok)) {
            break;
        }
        if (!probe.advance_token(vocab, tok)) {
            break;
        }
        uint32_t* row_ptr = dst_bitmasks + static_cast<size_t>(j + 1) * static_cast<size_t>(bitmask_words);
        fill_one_row_padded(probe, vocab, row_ptr, bitmask_words);
        ++rows_filled;
    }
    return rows_filled;
}

void SpecGrammarVerifier::plan_draft_verification(
    const GrammarMatcher& base_matcher,
    const VocabIndex&     vocab,
    const int32_t*        pending_drafts,
    int                   max_draft_k,
    SpecGrammarPlan&      out,
    int                   out_bitmask_words)
{
    out.clear();

    if (!base_matcher.is_valid() || !vocab.is_built()) {
        out.stop_reason = SpecGrammarStopReason::kInactive;
        return;
    }

    const int eff_words = (out_bitmask_words > 0) ? out_bitmask_words : vocab.num_words();
    if (eff_words <= 0) {
        out.stop_reason = SpecGrammarStopReason::kInactive;
        return;
    }

    out.bitmask_words      = eff_words;
    out.base_can_terminate = base_matcher.can_terminate();

    // Fast single-pass walk when max_draft_k > 0:
    // First probe valid prefix length (< 5 us), then allocate exact `(valid_k + 1) * eff_words`
    // once and fill all rows without reallocating!
    SpecGrammarStopReason stop_reason = SpecGrammarStopReason::kNoDrafts;
    bool                  end_term    = false;
    int32_t               bad_tok     = -1;

    const int valid_k = probe_valid_draft_prefix(
        base_matcher, vocab, pending_drafts, max_draft_k,
        &stop_reason, &end_term, &bad_tok);

    out.valid_k             = valid_k;
    out.qlen                = valid_k + 1;
    out.stop_reason         = stop_reason;
    out.end_terminated      = end_term;
    out.first_invalid_token = bad_tok;

    out.bitmasks.resize(static_cast<size_t>(out.qlen) * static_cast<size_t>(eff_words));
    (void)fill_per_position_bitmasks(
        base_matcher, vocab, pending_drafts, valid_k, out.bitmasks.data(), eff_words);
}

void SpecGrammarVerifier::plan_batch_verification(
    const BatchSlotSpecInput* slots,
    int                       num_reqs,
    int                       max_batch_spec_k,
    BatchSpecGrammarPlan&     out,
    int                       out_bitmask_words)
{
    out.clear();
    if (!slots || num_reqs <= 0) {
        return;
    }

    const int cap_k = std::max(0, max_batch_spec_k);

    // Phase 0: Zero-overhead fast scan — check if ANY slot is grammar-constrained!
    bool any_grammar       = false;
    int  vocab_words_found = 0;
    for (int r = 0; r < num_reqs; ++r) {
        const auto& s = slots[r];
        if (s.matcher != nullptr && s.matcher->is_valid() &&
            s.vocab != nullptr && s.vocab->is_built())
        {
            any_grammar = true;
            if (s.vocab->num_words() > vocab_words_found) {
                vocab_words_found = s.vocab->num_words();
            }
        }
    }

    out.num_reqs = num_reqs;

    if (!any_grammar) {
        // Strict zero-overhead bypass: no grammar active -> zero bitmask allocations or fills!
        int min_k = cap_k;
        for (int r = 0; r < num_reqs; ++r) {
            const int avail = (slots[r].pending_drafts != nullptr && slots[r].num_pending_drafts > 0)
                ? slots[r].num_pending_drafts
                : 0;
            if (avail < min_k) min_k = avail;
        }
        out.has_any_grammar     = false;
        out.batch_verify_k      = std::max(0, min_k);
        out.qlen                = out.batch_verify_k + 1;
        out.total_rows          = num_reqs * out.qlen;
        out.bitmask_words       = 0;
        out.use_per_row_bitmask = false;
        return;
    }

    const int eff_words = (out_bitmask_words > 0) ? out_bitmask_words : vocab_words_found;
    if (eff_words <= 0) {
        out.has_any_grammar = false;
        return;
    }

    out.has_any_grammar = true;
    out.bitmask_words   = eff_words;
    out.slot_valid_k.assign(static_cast<size_t>(num_reqs), 0);
    out.slot_stop_reasons.assign(static_cast<size_t>(num_reqs), SpecGrammarStopReason::kInactive);
    out.slot_has_grammar.assign(static_cast<size_t>(num_reqs), 0u);

    // Phase 1: Lightweight DFA-only prefix probe across all slots to find safe batch_verify_k
    // BEFORE generating any bitmasks (saves filling unused rows > batch_verify_k!).
    int batch_k = cap_k;
    for (int r = 0; r < num_reqs; ++r) {
        const auto& s = slots[r];
        const int slot_cap = std::min(cap_k, std::max(0, s.num_pending_drafts));
        const bool is_gram = (s.matcher != nullptr && s.matcher->is_valid() &&
                              s.vocab != nullptr && s.vocab->is_built());
        if (is_gram) {
            out.slot_has_grammar[static_cast<size_t>(r)] = 1u;
            SpecGrammarStopReason sr = SpecGrammarStopReason::kNoDrafts;
            const int vk = probe_valid_draft_prefix(
                *s.matcher, *s.vocab, s.pending_drafts, slot_cap, &sr);
            out.slot_valid_k[static_cast<size_t>(r)]      = vk;
            out.slot_stop_reasons[static_cast<size_t>(r)] = sr;
            if (vk < batch_k) batch_k = vk;
        } else {
            out.slot_has_grammar[static_cast<size_t>(r)] = 0u;
            const int avail = (s.pending_drafts != nullptr) ? slot_cap : 0;
            out.slot_valid_k[static_cast<size_t>(r)]      = avail;
            out.slot_stop_reasons[static_cast<size_t>(r)] = SpecGrammarStopReason::kInactive;
            if (avail < batch_k) batch_k = avail;
        }
    }

    out.batch_verify_k      = std::max(0, batch_k);
    out.qlen                = out.batch_verify_k + 1;
    out.total_rows          = num_reqs * out.qlen;
    out.use_per_row_bitmask = (out.batch_verify_k > 0);

    // Phase 2: Pack exact per-row bitmasks for `[num_reqs * qlen * eff_words]`.
    out.packed_bitmasks.resize(static_cast<size_t>(out.total_rows) * static_cast<size_t>(eff_words));
    const size_t req_stride_words = static_cast<size_t>(out.qlen) * static_cast<size_t>(eff_words);

    for (int r = 0; r < num_reqs; ++r) {
        uint32_t* req_dst = out.packed_bitmasks.data() + static_cast<size_t>(r) * req_stride_words;
        if (out.slot_has_grammar[static_cast<size_t>(r)] != 0u) {
            const auto& s = slots[r];
            (void)fill_per_position_bitmasks(
                *s.matcher, *s.vocab, s.pending_drafts, out.batch_verify_k, req_dst, eff_words);
        } else {
            // Unconstrained slot inside a mixed batch: all-1s bitmask -> zero writes on GPU!
            std::memset(req_dst, 0xFF, req_stride_words * sizeof(uint32_t));
        }
    }
}

int SpecGrammarVerifier::verify_and_advance_emitted(
    GrammarMatcher&      matcher,
    const VocabIndex&    vocab,
    const int32_t*       emitted_tokens,
    int                  nacc,
    int*                 out_accepted_valid_count,
    EmittedVerifyResult* out_details)
{
    EmittedVerifyResult res{};

    if (!matcher.is_valid() || !vocab.is_built() || !emitted_tokens || nacc <= 0) {
        res.matcher_terminated     = matcher.is_valid() ? matcher.is_terminated() : false;
        res.ready_for_jump_forward = matcher.is_valid() && !matcher.can_terminate() && !matcher.is_terminated();
        if (out_accepted_valid_count) *out_accepted_valid_count = 0;
        if (out_details)              *out_details              = res;
        return 0;
    }

    const int vocab_size = vocab.vocab_size();
    int accepted = 0;

    for (int j = 0; j < nacc; ++j) {
        const int32_t tok = emitted_tokens[j];
        if (tok < 0 || tok >= vocab_size) {
            res.first_rejected_index = j;
            res.first_rejected_token = tok;
            break;
        }

        // O(1) COW checkpoint guarantees atomic rollback if token violates DFA
        const auto cp = matcher.checkpoint();
        if (!matcher.advance_token(vocab, tok)) {
            matcher.restore(cp);
            res.first_rejected_index = j;
            res.first_rejected_token = tok;
            break;
        }

        ++accepted;

        // If EOS was accepted, stop immediately — never advance past EOS!
        if (vocab.is_eos(tok)) {
            res.terminated_on_eos = true;
            break;
        }
    }

    res.accepted_valid_count   = accepted;
    res.all_accepted           = (accepted == nacc);
    res.matcher_terminated     = matcher.is_terminated();
    res.ready_for_jump_forward = (!res.terminated_on_eos &&
                                  !matcher.can_terminate() &&
                                  !matcher.is_terminated());

    if (out_accepted_valid_count) *out_accepted_valid_count = accepted;
    if (out_details)              *out_details              = res;
    return accepted;
}

void SpecGrammarVerifier::apply_per_row_bitmask_cpu(
    float*          logits_f32,
    const uint32_t* per_row_bitmask_u32,
    int             bitmask_words,
    int             total_rows,
    int             vocab_size) noexcept
{
    if (!logits_f32 || !per_row_bitmask_u32 || bitmask_words <= 0 ||
        total_rows <= 0 || vocab_size <= 0)
    {
        return;
    }

    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int row = 0; row < total_rows; ++row) {
        float*          row_logits = logits_f32 + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);
        const uint32_t* mask_row   = per_row_bitmask_u32 + static_cast<size_t>(row) * static_cast<size_t>(bitmask_words);

        for (int w = 0; w < bitmask_words; ++w) {
            const uint32_t word = mask_row[w];
            if (word == 0xFFFFFFFFu) continue; // fast path identical to GPU kernel!
            const int v_base = w << 5;
            if (v_base >= vocab_size) break;
            const int v_end = std::min(vocab_size, v_base + 32);
            for (int v = v_base; v < v_end; ++v) {
                if (((word >> (v & 31)) & 1u) == 0u) {
                    row_logits[v] = neg_inf;
                }
            }
        }
        // Any vocab ID beyond bitmask_words * 32 is strictly masked out
        const int covered = bitmask_words << 5;
        for (int v = covered; v < vocab_size; ++v) {
            row_logits[v] = neg_inf;
        }
    }
}

} // namespace sybila::grammar
