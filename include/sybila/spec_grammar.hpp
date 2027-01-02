#pragma once

#include "sybila/grammar.hpp"
#include "sybila/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sybila::grammar {

// ============================================================================
// Speculative Decoding over Constrained Decoding (Pure C++20, Zero GPU Dep)
//
// Eliminates the `spec_k = 0` penalty on grammar-constrained requests
// (JSON Schema / Regex / forced tool_choice) while guaranteeing:
//   1. 100% grammar soundness: NEVER emits a token violating the compiled DFA.
//   2. Zero overhead when inactive: unconstrained batches make zero calls and
//      allocate zero bitmask memory.
//   3. Strict recurrent-state safety for Qwen4 GDN & NemoChonk GDP ping-pong
//      `committed_slot` state pools.
//   4. 100% lossless speculative verification for both greedy AND stochastic
//      sampling (target logits are masked with exact per-position bitmasks
//      before softmax/argmax, so invalid tokens have exact probability 0 and
//      the residual distribution max(0, p_target - q_draft) has zero mass on
//      invalid tokens).
//   5. Seamless interplay with Jump-Forward right after commit.
//
// ============================================================================
// GPU Kernel Integration Spec: 15-Line `per_row_bitmask` Extension
//
// In `src/kernels/generic/sampling/sampling_mtp.hip` and
// `src/kernels/arch/cdna/hip/sampling_mtp.hip`:
//
//   __global__ __launch_bounds__(256)
//   void apply_vocab_bitmask_kernel(
//       float*          __restrict__ full_logits_f32,
//       const uint32_t* __restrict__ vocab_bitmask_u32,
//       int32_t bitmask_words_per_req,
//       const int32_t*  __restrict__ req_slots,
//       int32_t rows_per_req,
//       int32_t vocab_size,
//       int32_t per_row_bitmask   // 0 = legacy slot*words; 1 = row_idx*words
//   ) {
//       const int32_t row_idx  = int32_t(blockIdx.x);
//       const int32_t r        = row_idx / rows_per_req;
//       const int32_t slot     = (req_slots != nullptr) ? req_slots[r] : r;
//       if (!per_row_bitmask && slot < 0) return;
//       const int32_t mask_row_id = per_row_bitmask ? row_idx : slot;
//       float*          row_logits = full_logits_f32 + int64_t(row_idx) * vocab_size;
//       const uint32_t* mask_row   = vocab_bitmask_u32 + int64_t(mask_row_id) * bitmask_words_per_req;
//       ... // identical vectorized word loop; 0xFFFFFFFFu words skip writes!
//   }
//
// Host wrapper `sybila_apply_vocab_bitmask_and_bias(..., int32_t per_row_bitmask = 0)`
// forwards `per_row_bitmask` to `apply_vocab_bitmask_kernel` while keeping
// `apply_sparse_logit_bias_kernel` indexed by `slot = req_slots[row_idx / rows_per_req]`.
//
// Zero-ABI-change fallback (works with the CURRENT kernel unmodified!):
//   1. Call `sybila_apply_vocab_bitmask_and_bias` with `req_slots = nullptr`,
//      `num_reqs = B * qlen`, `rows_per_req = 1`, `bias_* = nullptr` (since
//      `slot = row_idx / 1 = row_idx`, it ALREADY indexes `row_idx * bitmask_words`!).
//   2. If `apply_bias`, call `sybila_apply_vocab_bitmask_and_bias` with
//      `vocab_bitmask_u32 = nullptr`, `req_slots = step_req_slots`,
//      `num_reqs = B`, `rows_per_req = qlen`.
// ============================================================================

enum class SpecGrammarStopReason : uint8_t {
    kInactive     = 0, // matcher invalid or vocab unbuilt
    kNoDrafts     = 1, // max_draft_k <= 0 or pending_drafts == nullptr
    kAllValid     = 2, // all max_draft_k drafts valid and matcher still active
    kInvalidDraft = 3, // stopped at first invalid draft token draft[valid_k]
    kTerminated   = 4, // matcher reached is_terminated() (initially or after draft[valid_k-1])
    kEosDraft     = 5, // stopped before a valid EOS draft token (row valid_k allows EOS as bonus!)
};

inline const char* spec_grammar_stop_reason_name(SpecGrammarStopReason r) noexcept {
    switch (r) {
        case SpecGrammarStopReason::kInactive:     return "inactive";
        case SpecGrammarStopReason::kNoDrafts:     return "no_drafts";
        case SpecGrammarStopReason::kAllValid:     return "all_valid";
        case SpecGrammarStopReason::kInvalidDraft: return "invalid_draft";
        case SpecGrammarStopReason::kTerminated:   return "terminated";
        case SpecGrammarStopReason::kEosDraft:     return "eos_draft";
        default:                                   return "unknown";
    }
}

// Per-request speculative verification plan & per-position allowed-token bitmasks.
struct SpecGrammarPlan {
    int                   valid_k             = 0;     // longest valid draft prefix in [0 .. max_draft_k]
    int                   qlen                = 1;     // valid_k + 1 verify positions
    int                   bitmask_words       = 0;     // uint32_t words per row
    SpecGrammarStopReason stop_reason         = SpecGrammarStopReason::kInactive;
    bool                  base_can_terminate  = false; // can_terminate() at base_matcher (row 0)
    bool                  end_terminated      = false; // is_terminated() after advancing valid_k drafts
    int32_t               first_invalid_token = -1;    // offending/EOS draft token at index valid_k, or -1

    // Row-major per-position bitmasks: [qlen * bitmask_words] uint32_t words.
    //   row 0 = allowed tokens at `base_matcher` (for next_anchor -> verifies draft[0] or samples tok0)
    //   row j = allowed tokens AFTER advancing `base_matcher` by `pending_drafts[0 .. j-1]`
    //           (for draft[j-1] -> verifies draft[j] or samples bonus token at j == valid_k)
    // Directly matches GPU per-row layout `vocab_bitmask_u32 + row_idx * bitmask_words`.
    std::vector<uint32_t> bitmasks;

    void clear() noexcept {
        valid_k             = 0;
        qlen                = 1;
        bitmask_words       = 0;
        stop_reason         = SpecGrammarStopReason::kInactive;
        base_can_terminate  = false;
        end_terminated      = false;
        first_invalid_token = -1;
        bitmasks.clear();
    }

    const uint32_t* row_mask(int row_idx) const noexcept {
        if (row_idx < 0 || row_idx >= qlen || bitmask_words <= 0) return nullptr;
        const size_t off = static_cast<size_t>(row_idx) * static_cast<size_t>(bitmask_words);
        if (off + static_cast<size_t>(bitmask_words) > bitmasks.size()) return nullptr;
        return bitmasks.data() + off;
    }

    uint32_t* row_mask(int row_idx) noexcept {
        if (row_idx < 0 || row_idx >= qlen || bitmask_words <= 0) return nullptr;
        const size_t off = static_cast<size_t>(row_idx) * static_cast<size_t>(bitmask_words);
        if (off + static_cast<size_t>(bitmask_words) > bitmasks.size()) return nullptr;
        return bitmasks.data() + off;
    }

    bool is_token_allowed_at(int row_idx, int32_t tid) const noexcept {
        const uint32_t* row = row_mask(row_idx);
        return row != nullptr && bitmask_test(row, bitmask_words, tid);
    }
};

// Detailed post-verification commit outcome from `verify_and_advance_emitted`.
struct EmittedVerifyResult {
    int     accepted_valid_count   = 0;     // exact safe commit count in [0 .. nacc]
    bool    all_accepted           = false; // true iff accepted_valid_count == nacc
    bool    terminated_on_eos      = false; // true iff an EOS token was accepted (stopped right after EOS)
    bool    matcher_terminated     = false; // matcher.is_terminated() after advancing accepted tokens
    bool    ready_for_jump_forward = false; // !can_terminate() && !is_terminated() -> call Jump-Forward!
    int     first_rejected_index   = -1;    // index in [0 .. nacc-1] if any token failed DFA check
    int32_t first_rejected_token   = -1;
};

// Input descriptor for one slot inside a homogeneous or mixed (grammar + unconstrained) batch.
struct BatchSlotSpecInput {
    int                   req_slot           = -1;      // physical request slot ID
    const GrammarMatcher* matcher            = nullptr; // nullptr (or !is_valid()) => unconstrained slot
    const VocabIndex*     vocab              = nullptr; // required when matcher != nullptr
    const int32_t*        pending_drafts     = nullptr; // [num_pending_drafts] draft token IDs
    int                   num_pending_drafts = 0;       // available pending drafts for this slot
};

// Unified mixed-batch speculative grammar plan with packed per-row GPU bitmask buffer.
struct BatchSpecGrammarPlan {
    bool                  has_any_grammar     = false; // false => ZERO overhead bypass!
    int                   num_reqs            = 0;
    int                   batch_verify_k      = 0;     // safe common verify_k = min(valid_k_i) across batch
    int                   qlen                = 1;     // batch_verify_k + 1
    int                   total_rows          = 0;     // num_reqs * qlen
    int                   bitmask_words       = 0;     // uint32_t words per row
    bool                  use_per_row_bitmask = false; // true when has_any_grammar && batch_verify_k > 0

    // Per-slot diagnostics (length == num_reqs):
    std::vector<int>                   slot_valid_k;       // individual valid_k before batch min
    std::vector<SpecGrammarStopReason> slot_stop_reasons;
    std::vector<uint8_t>               slot_has_grammar;   // 1 if grammar-constrained, 0 if unconstrained

    // Packed per-row bitmask buffer ready for single H2D copy to GPU:
    //   size == total_rows * bitmask_words (EMPTY when !has_any_grammar!).
    //   Row `(r * qlen + j)` stores the allowed bitmask for batch slot `r`, verify position `j`.
    //   Unconstrained slots receive all-0xFFFFFFFFu words (zero logit writes in GPU kernel!).
    std::vector<uint32_t> packed_bitmasks;

    void clear() noexcept {
        has_any_grammar     = false;
        num_reqs            = 0;
        batch_verify_k      = 0;
        qlen                = 1;
        total_rows          = 0;
        bitmask_words       = 0;
        use_per_row_bitmask = false;
        slot_valid_k.clear();
        slot_stop_reasons.clear();
        slot_has_grammar.clear();
        packed_bitmasks.clear();
    }

    const uint32_t* row_mask(int req_idx, int pos_j) const noexcept {
        if (req_idx < 0 || req_idx >= num_reqs || pos_j < 0 || pos_j >= qlen || bitmask_words <= 0) {
            return nullptr;
        }
        const size_t row = static_cast<size_t>(req_idx) * static_cast<size_t>(qlen) + static_cast<size_t>(pos_j);
        const size_t off = row * static_cast<size_t>(bitmask_words);
        if (off + static_cast<size_t>(bitmask_words) > packed_bitmasks.size()) return nullptr;
        return packed_bitmasks.data() + off;
    }

    bool is_token_allowed_at(int req_idx, int pos_j, int32_t tid) const noexcept {
        const uint32_t* row = row_mask(req_idx, pos_j);
        return row != nullptr && bitmask_test(row, bitmask_words, tid);
    }
};

// ============================================================================
// SpecGrammarVerifier: Lightweight O(1)-COW Speculative Grammar Engine
// ============================================================================
class SpecGrammarVerifier {
public:
    // Ultra-fast DFA-only prefix probe (< 5 us CPU, zero bitmask fills, non-mutating):
    // Returns longest valid prefix `valid_k` in [0 .. max_draft_k] where every draft
    // token `pending_drafts[0 .. valid_k-1]` cleanly advances `base_matcher`.
    // Stops immediately on:
    //   - invalid token / out-of-range token ID (`kInvalidDraft`)
    //   - EOS draft token (`kEosDraft` if `can_terminate()`, else `kInvalidDraft`)
    //   - matcher termination (`is_terminated()` -> `kTerminated`)
    static int probe_valid_draft_prefix(
        const GrammarMatcher&  base_matcher,
        const VocabIndex&      vocab,
        const int32_t*         pending_drafts,
        int                    max_draft_k,
        SpecGrammarStopReason* out_stop_reason         = nullptr,
        bool*                  out_end_terminated      = nullptr,
        int32_t*               out_first_invalid_token = nullptr);

    // Walks `pending_drafts[0 .. max_draft_k-1]` on an O(1)-COW checkpointed copy of
    // `base_matcher` (never mutating `base_matcher`), determines longest valid prefix
    // `valid_k`, and populates `out.bitmasks[(valid_k + 1) * bitmask_words]`:
    //   - row 0 = allowed mask at `base_matcher`
    //   - row j = allowed mask AFTER advancing `pending_drafts[0 .. j-1]`
    // If `out_bitmask_words > 0`, uses that row stride and strictly zeroes any padded
    // trailing words beyond `vocab.num_words()` so padded model vocab IDs stay masked.
    static void plan_draft_verification(
        const GrammarMatcher& base_matcher,
        const VocabIndex&     vocab,
        const int32_t*        pending_drafts,
        int                   max_draft_k,
        SpecGrammarPlan&      out,
        int                   out_bitmask_words = 0);

    // Fills exactly `verify_k + 1` per-position bitmask rows directly into caller-owned
    // buffer `dst_bitmasks[(verify_k + 1) * bitmask_words]` (e.g. host-pinned GPU staging
    // buffer), assuming `pending_drafts[0 .. verify_k-1]` were already validated by
    // `probe_valid_draft_prefix`. Returns number of rows actually filled (`verify_k + 1`
    // on full success, or stops early if a draft unexpectedly fails).
    static int fill_per_position_bitmasks(
        const GrammarMatcher& base_matcher,
        const VocabIndex&     vocab,
        const int32_t*        pending_drafts,
        int                   verify_k,
        uint32_t*             dst_bitmasks,
        int                   bitmask_words);

    // Plans a homogeneous OR mixed batch (some slots grammar-constrained with `valid_k_i`,
    // some unconstrained with `spec_k`):
    //   - Zero-overhead bypass when NO slot has a valid grammar (`has_any_grammar = false`,
    //     empty `packed_bitmasks`).
    //   - Computes safe batch `batch_verify_k = min(valid_k_i)` across grammar slots
    //     clamped by `max_batch_spec_k` and unconstrained slots' `num_pending_drafts`
    //     (falls back cleanly to `batch_verify_k = 0` iff any slot requires `k == 0`).
    //   - Packs exact per-row bitmasks for ONLY `qlen = batch_verify_k + 1` rows per slot
    //     (never wastes CPU filling unused suffix rows beyond `batch_verify_k`!), filling
    //     unconstrained slots with all-0xFFFFFFFFu words.
    static void plan_batch_verification(
        const BatchSlotSpecInput* slots,
        int                       num_reqs,
        int                       max_batch_spec_k,
        BatchSpecGrammarPlan&     out,
        int                       out_bitmask_words = 0);

    // Double-checks every GPU-emitted accepted token `emitted_tokens[0 .. nacc-1]` against
    // `matcher` using O(1)-COW checkpoints, advancing `matcher` atomically through the
    // exact valid prefix and returning the safe commit count `accepted_valid_count`:
    //   - Guaranteed >= 1 whenever row 0 was masked with `bitmask(base_matcher)`.
    //   - Stops cleanly after accepting EOS (never advances past EOS).
    //   - Leaves `matcher` in the exact post-commit state ready for immediate
    //     `compute_jump_forward_bytes()` when `ready_for_jump_forward == true`.
    static int verify_and_advance_emitted(
        GrammarMatcher&      matcher,
        const VocabIndex&    vocab,
        const int32_t*       emitted_tokens,
        int                  nacc,
        int*                 out_accepted_valid_count = nullptr,
        EmittedVerifyResult* out_details              = nullptr);

    // Exact recurrent-state pool slot helper for Qwen4 GDN & NemoChonk GDP ping-pong:
    // Computes `(base_committed_slot + safe_commit_count) % state_pool_slots` safely.
    static constexpr int compute_safe_committed_slot(
        int base_committed_slot,
        int safe_commit_count,
        int state_pool_slots = kStatePoolSlots) noexcept
    {
        if (state_pool_slots <= 0) return 0;
        const int base = ((base_committed_slot % state_pool_slots) + state_pool_slots) % state_pool_slots;
        const int step = (safe_commit_count > 0) ? safe_commit_count : 0;
        return (base + step) % state_pool_slots;
    }

    // Exact CPU reference twin of GPU `apply_vocab_bitmask_kernel(..., per_row_bitmask=1)`:
    // Sets `logits_f32[row * vocab_size + v] = -INFINITY` wherever bit `v` of row `row`'s
    // bitmask is 0 (skipping 0xFFFFFFFFu words identically to the HIP kernel).
    static void apply_per_row_bitmask_cpu(
        float*          logits_f32,
        const uint32_t* per_row_bitmask_u32,
        int             bitmask_words,
        int             total_rows,
        int             vocab_size) noexcept;
};

} // namespace sybila::grammar
