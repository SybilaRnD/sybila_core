#include "sybila/ngram_spec.hpp"

#include <algorithm>

namespace sybila {

namespace {

constexpr uint32_t kRebasePosThreshold = 0xF0000000u;

} // namespace

// ============================================================================
// NgramSpecDrafter Implementation
// ============================================================================

NgramSpecDrafter::NgramSpecDrafter() {
    init(NgramSpecConfig{});
}

NgramSpecDrafter::NgramSpecDrafter(const NgramSpecConfig& cfg) {
    init(cfg);
}

int NgramSpecDrafter::round_up_pow2(int v) noexcept {
    const int clamped = std::clamp(v, kMinWindowTokens, kMaxWindowTokens);
    uint32_t u = static_cast<uint32_t>(clamped - 1);
    u |= (u >> 1);
    u |= (u >> 2);
    u |= (u >> 4);
    u |= (u >> 8);
    u |= (u >> 16);
    const uint32_t p2 = u + 1u;
    return static_cast<int>(std::min<uint32_t>(p2, static_cast<uint32_t>(kMaxWindowTokens)));
}

uint64_t NgramSpecDrafter::hash_ngram(const std::vector<int32_t>& ring,
                                      uint32_t ring_mask,
                                      uint32_t start_pos,
                                      int n) noexcept {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^
                 (static_cast<uint64_t>(n) * 0xBF58476D1CE4E5B9ULL);
    for (int i = 0; i < n; ++i) {
        const uint32_t tok =
            static_cast<uint32_t>(ring[(start_pos + static_cast<uint32_t>(i)) & ring_mask]);
        const uint64_t mix =
            static_cast<uint64_t>(tok) +
            0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(i + 1);
        h = splitmix64(h ^ mix);
    }
    return h;
}

void NgramSpecDrafter::init(const NgramSpecConfig& raw_cfg) {
    cfg_ = raw_cfg;
    cfg_.max_slots = std::clamp(cfg_.max_slots, 1, 4096);
    cfg_.n_max = std::clamp(cfg_.n_max, 1, kMaxSupportedN);
    cfg_.n_min = std::clamp(cfg_.n_min, 1, cfg_.n_max);
    cfg_.max_draft_k = std::clamp(cfg_.max_draft_k, 1, kMaxSpecK);
    cfg_.max_window_tokens = round_up_pow2(cfg_.max_window_tokens);
    cfg_.max_chain_walk = std::clamp(cfg_.max_chain_walk, 1, 256);

    ring_size_ = static_cast<uint32_t>(cfg_.max_window_tokens);
    ring_mask_ = ring_size_ - 1u;
    hash_size_ = ring_size_;
    hash_mask_ = hash_size_ - 1u;
    num_orders_ = cfg_.n_max - cfg_.n_min + 1;

    slots_.clear();
    slots_.resize(static_cast<size_t>(cfg_.max_slots));
}

void NgramSpecDrafter::ensure_slot_allocated(SlotIndex& sl) {
    if (sl.allocated) return;
    sl.ring.assign(ring_size_, 0);
    sl.orders.resize(static_cast<size_t>(num_orders_));
    for (auto& ord : sl.orders) {
        ord.head.assign(hash_size_, 0u);
        ord.prev.assign(ring_size_, 0u);
    }
    sl.base_pos = 1u;
    sl.total_pos = 1u;
    sl.allocated = true;
}

void NgramSpecDrafter::rebase_slot_hard(SlotIndex& sl) {
    if (!sl.allocated) return;

    const uint32_t count = sl.total_pos - sl.base_pos;
    const uint32_t live_len = std::min(count, ring_size_);
    const uint32_t live_start = sl.total_pos - live_len;

    std::vector<int32_t> saved(live_len);
    for (uint32_t i = 0; i < live_len; ++i) {
        saved[i] = sl.ring[(live_start + i) & ring_mask_];
    }

    for (auto& ord : sl.orders) {
        std::fill(ord.head.begin(), ord.head.end(), 0u);
        std::fill(ord.prev.begin(), ord.prev.end(), 0u);
    }
    sl.base_pos = 1u;
    sl.total_pos = 1u;

    for (uint32_t i = 0; i < live_len; ++i) {
        push_one_token(sl, saved[i]);
    }
}

void NgramSpecDrafter::push_one_token(SlotIndex& sl, int32_t tok) {
    if (sl.total_pos >= kRebasePosThreshold) {
        rebase_slot_hard(sl);
    }

    const uint32_t pos = sl.total_pos;
    sl.ring[pos & ring_mask_] = tok;
    sl.total_pos = pos + 1u;

    const uint32_t count = sl.total_pos - sl.base_pos;
    const uint32_t live_len = std::min(count, ring_size_);
    const uint32_t live_start = sl.total_pos - live_len;

    for (int oi = 0; oi < num_orders_; ++oi) {
        const int n = cfg_.n_min + oi;
        if (live_len < static_cast<uint32_t>(n)) break;

        const uint32_t start_pos = pos - static_cast<uint32_t>(n - 1);
        const uint64_t hv = hash_ngram(sl.ring, ring_mask_, start_pos, n);
        const uint32_t bucket = static_cast<uint32_t>(hv) & hash_mask_;

        OrderIndex& ord = sl.orders[static_cast<size_t>(oi)];
        const uint32_t old_head = ord.head[bucket];
        const uint32_t min_valid_end = live_start + static_cast<uint32_t>(n - 1);
        ord.prev[pos & ring_mask_] =
            (old_head >= min_valid_end && old_head < pos) ? old_head : 0u;
        ord.head[bucket] = pos;
    }
}

void NgramSpecDrafter::reset_slot(int slot) {
    if (slot < 0 || slot >= static_cast<int>(slots_.size())) return;
    SlotIndex& sl = slots_[static_cast<size_t>(slot)];
    if (!sl.allocated) {
        sl.base_pos = 1u;
        sl.total_pos = 1u;
        return;
    }

    // O(1) epoch advance invalidates all prior head/prev positions without memset!
    if (sl.total_pos >= kRebasePosThreshold) {
        for (auto& ord : sl.orders) {
            std::fill(ord.head.begin(), ord.head.end(), 0u);
            std::fill(ord.prev.begin(), ord.prev.end(), 0u);
        }
        sl.base_pos = 1u;
        sl.total_pos = 1u;
    } else {
        const uint32_t next_epoch = sl.total_pos + 1u;
        sl.base_pos = next_epoch;
        sl.total_pos = next_epoch;
    }
}

void NgramSpecDrafter::reset_all() {
    for (int s = 0; s < static_cast<int>(slots_.size()); ++s) {
        reset_slot(s);
    }
}

void NgramSpecDrafter::ingest_prompt(int slot, const int32_t* toks, int len) {
    if (slot < 0 || slot >= static_cast<int>(slots_.size())) return;
    reset_slot(slot);
    if (!toks || len <= 0) return;

    SlotIndex& sl = slots_[static_cast<size_t>(slot)];
    ensure_slot_allocated(sl);

    // If prompt exceeds bounded window capacity, only index the trailing window suffix.
    int start_idx = 0;
    if (len > cfg_.max_window_tokens) {
        start_idx = len - cfg_.max_window_tokens;
    }
    for (int i = start_idx; i < len; ++i) {
        push_one_token(sl, toks[i]);
    }
}

void NgramSpecDrafter::append_tokens(int slot, const int32_t* toks, int len) {
    if (slot < 0 || slot >= static_cast<int>(slots_.size())) return;
    if (!toks || len <= 0) return;

    int start_idx = 0;
    if (len >= cfg_.max_window_tokens) {
        // Incoming span fills/exceeds entire ring capacity -> clean epoch reset avoids
        // any transient cross-boundary n-grams with soon-to-be-evicted tokens.
        reset_slot(slot);
        start_idx = len - cfg_.max_window_tokens;
    }

    SlotIndex& sl = slots_[static_cast<size_t>(slot)];
    ensure_slot_allocated(sl);

    for (int i = start_idx; i < len; ++i) {
        push_one_token(sl, toks[i]);
    }
}

void NgramSpecDrafter::append_token(int slot, int32_t tok) {
    append_tokens(slot, &tok, 1);
}

int NgramSpecDrafter::propose_draft(int slot, int k_wanted, int32_t* out_draft_ids) const {
    if (slot < 0 || slot >= static_cast<int>(slots_.size())) return 0;
    if (k_wanted <= 0 || !out_draft_ids) return 0;

    const SlotIndex& sl = slots_[static_cast<size_t>(slot)];
    if (!sl.allocated) return 0;

    const uint32_t count = sl.total_pos - sl.base_pos;
    const uint32_t live_len = std::min(count, ring_size_);
    if (live_len < static_cast<uint32_t>(cfg_.n_min)) return 0;

    const uint32_t live_start = sl.total_pos - live_len;
    const uint32_t last_pos = sl.total_pos - 1u;
    const int k_cap = std::min(k_wanted, cfg_.max_draft_k);

    const int max_n = std::min(cfg_.n_max, static_cast<int>(live_len));

    // Search longest n-gram (max_n down to n_min), preferring the most recent exact match.
    for (int n = max_n; n >= cfg_.n_min; --n) {
        const int oi = n - cfg_.n_min;
        const OrderIndex& ord = sl.orders[static_cast<size_t>(oi)];

        const uint32_t suffix_start = last_pos - static_cast<uint32_t>(n - 1);
        const uint64_t hv = hash_ngram(sl.ring, ring_mask_, suffix_start, n);
        const uint32_t bucket = static_cast<uint32_t>(hv) & hash_mask_;

        const uint32_t min_valid_end = live_start + static_cast<uint32_t>(n - 1);

        uint32_t cand = ord.head[bucket];
        // Skip the current suffix position itself (it has no following tokens yet)
        if (cand == last_pos) {
            cand = ord.prev[last_pos & ring_mask_];
        }

        for (int step = 0; step < cfg_.max_chain_walk; ++step) {
            if (cand < min_valid_end || cand >= last_pos) break;

            // Exact token verification (eliminates hash collisions 100%)
            const uint32_t cand_start = cand - static_cast<uint32_t>(n - 1);
            bool exact = true;
            for (int j = 0; j < n; ++j) {
                const int32_t a = sl.ring[(cand_start + static_cast<uint32_t>(j)) & ring_mask_];
                const int32_t b = sl.ring[(suffix_start + static_cast<uint32_t>(j)) & ring_mask_];
                if (a != b) {
                    exact = false;
                    break;
                }
            }

            if (exact) {
                // Strictly bounded by historical tokens strictly after `cand` up to `last_pos`:
                // immune to self-overlapping infinite loops and out-of-bounds reads!
                const uint32_t avail = last_pos - cand;
                const int draft_len =
                    static_cast<int>(std::min<uint32_t>(static_cast<uint32_t>(k_cap), avail));
                for (int j = 0; j < draft_len; ++j) {
                    out_draft_ids[j] =
                        sl.ring[(cand + 1u + static_cast<uint32_t>(j)) & ring_mask_];
                }
                return draft_len;
            }

            const uint32_t next_cand = ord.prev[cand & ring_mask_];
            if (next_cand >= cand) break; // strict monotonicity guard against any cycle
            cand = next_cand;
        }
    }

    return 0;
}

int NgramSpecDrafter::slot_token_count(int slot) const noexcept {
    if (slot < 0 || slot >= static_cast<int>(slots_.size())) return 0;
    const SlotIndex& sl = slots_[static_cast<size_t>(slot)];
    if (!sl.allocated) return 0;
    const uint32_t count = sl.total_pos - sl.base_pos;
    return static_cast<int>(std::min(count, ring_size_));
}

} // namespace sybila
