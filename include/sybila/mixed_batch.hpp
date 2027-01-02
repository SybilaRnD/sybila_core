#pragma once

#include "sybila/types.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace sybila {

// ============================================================================
// Sarathi / vLLM-V1 Style Mixed Prefill + Decode Token-Budget Planner & Packer
// (100% Pure C++20, Zero GPU Dependency, Zero Hardcoded GPU Timing Tables!)
//
// Core Design Principles (RULES.md compliant):
//   1. Strict Zero-Overhead Bypass when no prefill is active (O(1) early exit,
//      zero heap allocations, decode stays on its unmodified fast path).
//   2. Dimensionless Online Self-Calibrating TBT Guard:
//        ratio = observed_mixed_step_ms / ema_pure_decode_ms
//      Starts purely from dimensionless config (`token_budget`, `target_tbt_ratio`),
//      shrinks `prefill_chunk_len` smoothly whenever TBT spikes above
//      `target_tbt_ratio`, and recovers back toward `token_budget` when smooth.
//   3. Strict Recurrent-State & HIPGraph Safety:
//      - Stateless, non-PP, non-MM, non-prompt-logprobs, non-HIPGraph-locked
//        steps can fuse decode + bounded prefill chunk into a SINGLE forward pass
//        (`can_fuse_in_single_step = true`).
//      - Recurrent architectures (Qwen4 GDN, NemoChonk GDP with `committed_slot`
//        ping-pong), PP > 1, multimodal prefill, `prompt_logprobs`, or active
//        HIPGraph-locked decode batches cleanly fall back to `interleave_small_chunk`
//        so Unified HIPGraph stays 100% active on decode with zero state hazards!
//   4. Zero-Gather Contiguous LM-Head Packing (`MixedBatchPacking`):
//      Packs [prefill_chunk | decode_tokens] so `lm_head_tok_offset` and
//      `lm_head_num_toks` form ONE contiguous row slice for BOTH non-final and
//      final prefill chunks — matching `TargetForwardArgs` directly!
// ============================================================================

struct MixedBatchConfig {
    int    token_budget        = 512;   // unified step token budget when decode is active
    int    min_prefill_chunk   = 64;    // minimum prefill chunk floor under TBT throttling
    int    max_prefill_chunk   = 4096;  // full prefill chunk when no decode slots are active
    bool   enable_mixed_step   = true;  // allow fusing prefill + decode in one forward pass
    double target_tbt_ratio    = 1.5;   // max acceptable observed_mixed_ms / ema_pure_decode_ms

    // Generic dimensionless TBT feedback & safety bounds (zero hardware ms constants!)
    int    max_prompt_lp_chunk = 511;   // cap when want_prompt_lp == true (fits full_logits + backup & avoids L20 trim)
    double ema_alpha           = 0.15;  // EWMA smoothing factor for live step times
    double shrink_factor       = 0.75;  // multiplicative chunk backoff on ratio > target_tbt_ratio
    double grow_factor         = 1.15;  // smooth recovery factor when ratio <= target * smooth_margin
    double smooth_margin       = 0.85;  // hysteresis deadband lower edge (fraction of target_tbt_ratio)
    int    grow_cooldown_steps = 2;     // consecutive smooth mixed steps before growing budget
};

// Runtime architecture & batch capabilities governing fused vs interleaved safety.
struct MixedBatchRuntimeCaps {
    bool supports_recurrent_state = false; // true for Qwen4 GDN / NemoChonk GDP -> interleave only!
    bool is_pp_enabled            = false; // true when pp_size > 1 -> interleave only!
    bool decode_hipgraph_active   = false; // true when decode batch is HIPGraph-locked -> keep decode on HIPGraph!
    int  max_dec_toks             = 512;   // arena max_dec_toks for prompt_logprobs row-cap safety
};

// Descriptor of an active decode slot (each needing `qlen = verify_k + 1` tokens).
struct ActiveDecodeSlotInfo {
    int slot_id     = -1;
    int cur_seq_len = 0;
    int qlen        = 1;     // verify_k + 1
    int priority    = 0;
};

// Descriptor of an active prefill (or Jump-Forward continue) slot.
struct ActivePrefillSlotInfo {
    int  slot_id               = -1;
    int  prefill_pos           = 0;     // current KV start position of next chunk
    int  remaining_prompt_toks = 0;     // tokens remaining to prefill (> 0)
    int  next_prefix_ckpt      = -1;    // next RadixPrefixCache checkpoint pos (> prefill_pos), or <= 0 if none
    int  priority              = 0;     // higher value = higher scheduling priority
    bool is_mm                 = false; // multimodal vision prefill -> cannot fuse with text decode
    bool want_prompt_lp        = false; // needs full-chunk prompt_logprobs -> cap & interleave
    bool is_jf_continue        = false; // Jump-Forward continuation chunk
};

enum class MixedStepMode : uint8_t {
    kIdle            = 0, // neither decode nor prefill active
    kDecodeOnly      = 1, // zero prefill active -> strict zero-overhead bypass!
    kPrefillOnly     = 2, // no active decode -> full max_prefill_chunk
    kFusedMixed      = 3, // decode + bounded prefill chunk fused in 1 forward pass
    kInterleaveChunk = 4, // separate bounded prefill chunk + separate HIPGraph-safe decode step
};

enum class MixedFallbackReason : uint8_t {
    kNone              = 0,
    kDisabledByConfig  = 1, // cfg.enable_mixed_step == false
    kRecurrentArch     = 2, // Qwen4 GDN / NemoChonk GDP recurrent committed_slot safety
    kPipelineParallel  = 3, // pp_size > 1 wave-pipelined decode
    kHipGraphLocked    = 4, // keep active decode batch inside captured Unified HIPGraph
    kMultimodalPrefill = 5, // selected prefill has multimodal vision embeds / M-RoPE
    kPromptLogprobs    = 6, // selected prefill needs full-chunk prompt_logprobs
    kBudgetExceeded    = 7, // decode_tokens leave < min_prefill_chunk room (and tail doesn't fit)
};

inline const char* mixed_step_mode_name(MixedStepMode m) noexcept {
    switch (m) {
        case MixedStepMode::kIdle:            return "idle";
        case MixedStepMode::kDecodeOnly:      return "decode_only";
        case MixedStepMode::kPrefillOnly:     return "prefill_only";
        case MixedStepMode::kFusedMixed:      return "fused_mixed";
        case MixedStepMode::kInterleaveChunk: return "interleave_chunk";
        default:                              return "unknown";
    }
}

inline const char* mixed_fallback_reason_name(MixedFallbackReason r) noexcept {
    switch (r) {
        case MixedFallbackReason::kNone:              return "none";
        case MixedFallbackReason::kDisabledByConfig:  return "disabled_by_config";
        case MixedFallbackReason::kRecurrentArch:     return "recurrent_arch";
        case MixedFallbackReason::kPipelineParallel:  return "pipeline_parallel";
        case MixedFallbackReason::kHipGraphLocked:    return "hipgraph_locked";
        case MixedFallbackReason::kMultimodalPrefill: return "multimodal_prefill";
        case MixedFallbackReason::kPromptLogprobs:    return "prompt_logprobs";
        case MixedFallbackReason::kBudgetExceeded:    return "budget_exceeded";
        default:                                      return "unknown";
    }
}

struct MixedStepPlan {
    MixedStepMode       mode                    = MixedStepMode::kIdle;
    MixedFallbackReason fallback_reason         = MixedFallbackReason::kNone;
    int                 prefill_slot_id         = -1;    // chosen prefill slot_id, or -1 if none
    int                 prefill_input_index     = -1;    // index into caller's prefill slice, or -1
    int                 prefill_chunk_len       = 0;     // exact tokens to process for chosen prefill
    int                 decode_slot_count       = 0;     // B_dec
    int                 decode_tokens           = 0;     // sum of qlen across decode slots
    int                 effective_token_budget  = 0;     // live TBT-calibrated token budget
    int                 total_step_tokens       = 0;     // fused: decode + prefill; otherwise primary step tokens
    bool                can_fuse_in_single_step = false; // true iff mode == kFusedMixed
    bool                interleave_small_chunk  = false; // true iff mode == kInterleaveChunk
    bool                hits_prefix_ckpt        = false; // true iff chunk_end snapped to next_prefix_ckpt
    bool                is_final_prefill_chunk  = false; // true iff chunk completes remaining_prompt_toks
};

struct MixedBatchTbtTelemetry {
    double   ema_pure_decode_ms = 0.0;
    double   ema_mixed_step_ms  = 0.0;
    double   last_tbt_ratio     = 1.0;
    int      current_budget     = 0;
    uint64_t pure_decode_obs    = 0;
    uint64_t mixed_step_obs     = 0;
    uint64_t shrink_events      = 0;
    uint64_t grow_events        = 0;
};

// ============================================================================
// MixedBatchPlanner: Sarathi Token-Budget & Dimensionless TBT Controller
// ============================================================================
class MixedBatchPlanner {
public:
    MixedBatchPlanner();
    explicit MixedBatchPlanner(const MixedBatchConfig& cfg);

    // Reconfigure planner (sanitizes all config fields; NaN/Inf-safe).
    void configure(const MixedBatchConfig& cfg) noexcept;

    // Reset live TBT calibration state back to initial `cfg_.token_budget`.
    void reset_tbt_state() noexcept;

    const MixedBatchConfig& config() const noexcept { return cfg_; }
    int                     current_token_budget() const noexcept { return current_budget_; }
    MixedBatchTbtTelemetry  telemetry() const noexcept;

    // Inline zero-overhead guard for hot scheduler loop:
    // If `!has_any_prefill`, caller skips MixedBatchPlanner completely!
    static constexpr bool needs_planning(int num_active_prefills) noexcept {
        return num_active_prefills > 0;
    }

    // Plan the next step given active decode slots and active prefill slots.
    // Pure, zero-allocation, O(num_decodes + num_prefills).
    MixedStepPlan plan(const ActiveDecodeSlotInfo*  decode_slots,
                       int                          num_decodes,
                       const ActivePrefillSlotInfo* prefill_slots,
                       int                          num_prefills,
                       const MixedBatchRuntimeCaps& caps = MixedBatchRuntimeCaps{}) const noexcept;

    // Convenience vector overload.
    MixedStepPlan plan(const std::vector<ActiveDecodeSlotInfo>&  decode_slots,
                       const std::vector<ActivePrefillSlotInfo>& prefill_slots,
                       const MixedBatchRuntimeCaps&              caps = MixedBatchRuntimeCaps{}) const noexcept {
        return plan(decode_slots.empty() ? nullptr : decode_slots.data(),
                    static_cast<int>(decode_slots.size()),
                    prefill_slots.empty() ? nullptr : prefill_slots.data(),
                    static_cast<int>(prefill_slots.size()),
                    caps);
    }

    // Feed live measured pure-decode step latency (ms) to anchor the dimensionless TBT ratio.
    // NaN / Inf / <= 0 values are safely ignored.
    void observe_pure_decode_step(double pure_decode_step_ms) noexcept;

    // Feed live measured mixed-step (or interleaved prefill+decode cycle) TBT latency (ms).
    // Computes dimensionless ratio `observed_mixed_step_ms / ema_pure_decode_ms`:
    //   - ratio > target_tbt_ratio                -> shrinks current_budget toward min_prefill_chunk
    //   - ratio <= target_tbt_ratio*smooth_margin -> grows current_budget smoothly toward token_budget
    // NaN / Inf / <= 0 values or unanchored baseline are safely ignored.
    void observe_mixed_step(double observed_mixed_step_ms,
                            int    prefill_tokens_used,
                            int    decode_tokens_used) noexcept;

private:
    static MixedBatchConfig sanitize_config(const MixedBatchConfig& raw) noexcept;
    static int select_prefill_index(const ActivePrefillSlotInfo* prefill_slots,
                                    int                          num_prefills) noexcept;

    MixedBatchConfig cfg_{};
    double           ema_pure_decode_ms_ = 0.0;
    double           ema_mixed_step_ms_  = 0.0;
    double           last_tbt_ratio_     = 1.0;
    int              current_budget_     = 512;
    int              smooth_streak_      = 0;
    uint64_t         pure_decode_obs_    = 0;
    uint64_t         mixed_step_obs_     = 0;
    uint64_t         shrink_events_      = 0;
    uint64_t         grow_events_        = 0;
};

// ============================================================================
// MixedBatchPacking: Unified Packed Arrays for Fused Prefill + Decode Forward
//
// Layout invariant (Prefill Chunk FIRST, Decode Slots SECOND):
//   tokens[0 .. clen-1]                  = prefill chunk (only [clen-1] needs LM head if final)
//   tokens[clen .. clen + N_dec - 1]     = decode slots  (all N_dec rows need LM head)
//
// Why Prefill-First is optimal for `sybila_core` (`TargetForwardArgs`):
//   - Non-final prefill + decode: `lm_head_tok_offset = clen`,     `lm_head_num_toks = N_dec`
//   - Final prefill + decode:     `lm_head_tok_offset = clen - 1`, `lm_head_num_toks = 1 + N_dec`
//   In BOTH cases, the LM-head input is ONE contiguous slice -> ZERO gather kernel!
// ============================================================================

struct PrefillPackInput {
    int            req_slot       = -1;
    const int32_t* tokens         = nullptr; // [chunk_len]
    int            start_pos      = 0;       // KV start position of tokens[0]
    int            chunk_len      = 0;       // number of tokens in this prefill chunk
    bool           is_final_chunk = false;   // true iff this chunk finishes the prompt & predicts tok0
    bool           want_prompt_lp = false;   // true iff prompt_logprobs needs LM head on all chunk rows
    const int64_t* kv_slots       = nullptr; // optional pre-resolved [chunk_len]; else uses kv_fn
};

struct DecodePackInput {
    int            req_slot    = -1;
    int            cur_seq_len = 0;       // position of tokens[0] (next_anchor)
    const int32_t* tokens      = nullptr; // [qlen]: {next_anchor, draft[0..k-1]}
    int            qlen        = 1;       // verify_k + 1
    const int64_t* kv_slots    = nullptr; // optional pre-resolved [qlen]; else uses kv_fn
};

// Packed step metadata matching CommonScratchArena host->device upload buffers 1-to-1.
struct MixedPackedBatch {
    int total_tokens         = 0;
    int num_reqs             = 0;
    int prefill_tok_offset   = -1; // 0 when prefill present, -1 otherwise
    int prefill_tok_count    = 0;
    int decode_tok_offset    = -1; // prefill_tok_count when decode present, -1 otherwise
    int decode_tok_count     = 0;

    // Contiguous LM-head window directly compatible with TargetForwardArgs:
    int lm_head_tok_offset   = 0;
    int lm_head_num_toks     = 0;

    // Exact row offsets INSIDE the LM-head output tensor [0 .. lm_head_num_toks - 1]:
    int prefill_lm_out_row   = -1; // row index of prefill's tok0 prediction, or -1 if none
    int decode_lm_out_offset = -1; // start row of decode predictions in LM-head output, or -1 if none

    // Worst-case KV context length across prefill end and decode 2*K sparse horizon:
    int max_ctx_len          = 0;

    // Core GPU upload arrays (directly matching CommonScratchArena::step_*):
    std::vector<int32_t> input_ids;         // [total_tokens]
    std::vector<int64_t> positions;         // [total_tokens]
    std::vector<int64_t> kv_slots;          // [total_tokens]
    std::vector<int32_t> tok_req_slot;      // [total_tokens]
    std::vector<int32_t> req_slots;         // [num_reqs]
    std::vector<int32_t> q_start_loc;       // [num_reqs + 1]

    // Clean LM-head output extraction maps:
    std::vector<int32_t> lm_row_to_tok_idx;   // [lm_head_num_toks]: packed token idx for each LM row
    std::vector<int32_t> decode_req_lm_start; // [B_dec]: LM output start row for decode slot r
    std::vector<int32_t> decode_req_qlen;     // [B_dec]: qlen for decode slot r

    void clear() noexcept {
        total_tokens         = 0;
        num_reqs             = 0;
        prefill_tok_offset   = -1;
        prefill_tok_count    = 0;
        decode_tok_offset    = -1;
        decode_tok_count     = 0;
        lm_head_tok_offset   = 0;
        lm_head_num_toks     = 0;
        prefill_lm_out_row   = -1;
        decode_lm_out_offset = -1;
        max_ctx_len          = 0;
        input_ids.clear();
        positions.clear();
        kv_slots.clear();
        tok_req_slot.clear();
        req_slots.clear();
        q_start_loc.clear();
        lm_row_to_tok_idx.clear();
        decode_req_lm_start.clear();
        decode_req_qlen.clear();
    }

    bool empty() const noexcept { return total_tokens == 0; }
};

class MixedBatchPacking {
public:
    using KvSlotFn = int64_t (*)(const void* user_ctx, int req_slot, int pos);

    // Build unified packed arrays for a fused prefill+decode step (or prefill-only / decode-only).
    // Returns true on valid pack (even if empty when both prefill & decodes are empty),
    // false on invalid inputs (e.g. null token pointer with positive count, negative slot/pos).
    static bool pack(const PrefillPackInput* prefill,
                     const DecodePackInput*  decodes,
                     int                     num_decodes,
                     MixedPackedBatch&       out,
                     KvSlotFn                kv_fn     = nullptr,
                     const void*             kv_ctx    = nullptr);

    // Convenience overload accepting any callable `int64_t(int req_slot, int pos)`.
    template <typename KvCallable>
    static bool pack_with_kv(const PrefillPackInput* prefill,
                             const DecodePackInput*  decodes,
                             int                     num_decodes,
                             MixedPackedBatch&       out,
                             KvCallable&&            kv_callable)
    {
        auto thunk = [](const void* ctx, int req_slot, int pos) -> int64_t {
            const auto& fn = *static_cast<const std::remove_reference_t<KvCallable>*>(ctx);
            return fn(req_slot, pos);
        };
        return pack(prefill, decodes, num_decodes, out, thunk, &kv_callable);
    }
};

} // namespace sybila
