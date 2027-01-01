#pragma once

#include "sybila/types.hpp"

#include <cstdint>
#include <vector>

namespace sybila {

// ============================================================================
// Zero-Weight Prompt Lookup / N-gram Speculative Drafter (Pure C++20, 0% HIP)
//
// Maintains a bounded per-slot rolling ring buffer + LZ77-style chained hash
// index over prompt + generated tokens:
//   - Bounded memory per active slot (default 64K token window, lazily allocated).
//   - O(1) amortized append (`ingest_prompt`, `append_tokens`) & O(1) reset.
//   - O(1) bounded suffix lookup (`propose_draft`), searching n_max down to n_min
//     and preferring the most recent exact match so code edits, diffs, RAG, and
//     JSON rewrites draft immediately with zero model weights!
//   - Safe against hash collisions (exact token verification), self-overlapping
//     infinite loops, ring wrap-around, and out-of-bounds slot/buffer inputs.
// ============================================================================

struct NgramSpecConfig {
    int max_slots         = kMaxBatchSize; // maximum concurrent request slots
    int n_max             = 5;             // longest n-gram order to query (default 5)
    int n_min             = 3;             // shortest n-gram order to query (default 3)
    int max_draft_k       = 5;             // cap on drafted tokens per proposal (default 5)
    int max_window_tokens = 65536;         // bounded ring capacity per slot (rounded to power of 2)
    int max_chain_walk    = 16;            // O(1) bound on collision-chain inspection per order
};

class NgramSpecDrafter {
public:
    static constexpr int kMaxSupportedN    = 16;
    static constexpr int kMinWindowTokens  = 256;
    static constexpr int kMaxWindowTokens  = 262144;

    NgramSpecDrafter();
    explicit NgramSpecDrafter(const NgramSpecConfig& cfg);

    // Initialize or reconfigure the drafter (clears all slots).
    void init(const NgramSpecConfig& cfg);

    // Reset a single slot's rolling window & hash index (O(1) via epoch advance).
    void reset_slot(int slot);

    // Reset all slots.
    void reset_all();

    // Reset `slot` and index prompt tokens [0..len). If len > max_window_tokens,
    // indexes the trailing max_window_tokens suffix so memory/work stays bounded.
    void ingest_prompt(int slot, const int32_t* toks, int len);

    // Append newly accepted/generated tokens to `slot`'s rolling window & index.
    void append_tokens(int slot, const int32_t* toks, int len);
    void append_token(int slot, int32_t tok);

    // Search longest matching n-gram (n_max down to n_min), preferring the most
    // recent exact match strictly prior to the current suffix. Copies up to
    // min(k_wanted, max_draft_k) historical following tokens into `out_draft_ids`
    // without crossing `last_pos` (immune to self-overlapping infinite loops).
    // Returns actual draft count in [0, k_wanted].
    int propose_draft(int slot, int k_wanted, int32_t* out_draft_ids) const;

    // Introspection helpers.
    int slot_token_count(int slot) const noexcept;
    const NgramSpecConfig& config() const noexcept { return cfg_; }

private:
    struct OrderIndex {
        std::vector<uint32_t> head; // [hash_size] -> most recent 1-based end position
        std::vector<uint32_t> prev; // [ring_size] -> previous 1-based end position in bucket
    };

    struct SlotIndex {
        bool                  allocated = false;
        uint32_t              base_pos  = 1u; // inclusive start of current request
        uint32_t              total_pos = 1u; // exclusive end of current request
        std::vector<int32_t>  ring;           // [ring_size] circular token buffer
        std::vector<OrderIndex> orders;       // [n_max - n_min + 1], order i -> n = n_min + i
    };

    static int round_up_pow2(int v) noexcept;
    static uint64_t hash_ngram(const std::vector<int32_t>& ring,
                               uint32_t ring_mask,
                               uint32_t start_pos,
                               int n) noexcept;

    void ensure_slot_allocated(SlotIndex& sl);
    void rebase_slot_hard(SlotIndex& sl);
    void push_one_token(SlotIndex& sl, int32_t tok);

    NgramSpecConfig       cfg_;
    uint32_t              ring_size_ = 65536u;
    uint32_t              ring_mask_ = 65535u;
    uint32_t              hash_size_ = 65536u;
    uint32_t              hash_mask_ = 65535u;
    int                   num_orders_ = 3; // n_max - n_min + 1
    std::vector<SlotIndex> slots_;
};

} // namespace sybila
