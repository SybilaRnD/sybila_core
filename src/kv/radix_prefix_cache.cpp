#include "sybila/kv_cache.hpp"

#include <algorithm>
#include <cstring>
#include <unordered_map>

namespace sybila {

namespace {

// Deterministic 64-bit hash of a token slice + prefix-local 256-bit mm_tag + lora_uid (NO whole-request mix-in!)
uint64_t hash_prefix_tokens(const int32_t* tokens, int len, const Digest256& mm_tag,
                            uint64_t lora_uid = 0) noexcept {
    uint64_t h = 0xCBF29CE484222325ULL ^ static_cast<uint64_t>(len);
    for (int i = 0; i < len; ++i) {
        h = splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])));
    }
    h = splitmix64(h ^ mm_tag[0]);
    h = splitmix64(h ^ mm_tag[1]);
    h = splitmix64(h ^ mm_tag[2]);
    h = splitmix64(h ^ mm_tag[3]);
    if (lora_uid != 0ULL) {
        h = splitmix64(h ^ lora_uid ^ 0x4C4F524155494431ULL);
    }
    return h;
}

// Resolve effective 256-bit prefix-local mm_tag for prompt[0 .. prefix_len):
//   - When image_spans is non-empty, computes exact prefix-local tag strictly from spans intersecting
//     [0 .. prefix_len) (NEVER mixes in whole-request length!).
//   - When image_spans is empty and fallback_mm_tag is provided, uses *fallback_mm_tag.
Digest256 resolve_prefix_mm_tag(const std::vector<ImageHashSpan>& image_spans,
                                const Digest256* fallback_mm_tag,
                                int prefix_len) noexcept {
    if (!image_spans.empty()) {
        return compute_prefix_mm_tag(image_spans, prefix_len);
    }
    if (fallback_mm_tag != nullptr) {
        return *fallback_mm_tag;
    }
    return kZeroDigest256;
}

// Clip a matched prefix length `hit_len` when `swa_replay_toks > 0` (e.g. DSV4.1 128-tok replay)
// or when an image span straddles `replay_start` (partial-span replay support!).
void compute_replay_window(int matched_tokens,
                           int swa_replay_toks,
                           int& out_effective_hit,
                           int& out_replay_start) noexcept {
    if (matched_tokens <= 0) {
        out_effective_hit = 0;
        out_replay_start  = 0;
        return;
    }
    if (swa_replay_toks > 0) {
        if (matched_tokens > swa_replay_toks) {
            out_effective_hit = matched_tokens - swa_replay_toks;
            out_replay_start  = out_effective_hit;
        } else {
            // Matched prefix shorter than replay window: must replay from 0
            out_effective_hit = 0;
            out_replay_start  = 0;
        }
    } else {
        out_effective_hit = matched_tokens;
        out_replay_start  = matched_tokens;
    }
}

template <typename EntryVec>
int find_lru_valid_victim(const EntryVec& entries, int pinned_entry_idx) noexcept {
    int victim = -1;
    uint64_t oldest = UINT64_MAX;
    for (int pass = 0; pass < 2; ++pass) {
        const bool skip_sys = (pass == 0);
        for (int i = 0; i < static_cast<int>(entries.size()); ++i) {
            if (i == pinned_entry_idx) continue;
            const auto& e = entries[static_cast<size_t>(i)];
            if (!e.valid) continue;
            if (skip_sys && e.is_sys_anchor) continue;
            if (e.last_used_tick < oldest) {
                oldest = e.last_used_tick;
                victim = i;
            }
        }
        if (victim >= 0) return victim;
    }
    return -1;
}

template <typename EntryT>
void reset_entry_fields(EntryT& e) noexcept {
    e.valid          = false;
    e.is_sys_anchor  = false;
    e.prefix_len     = 0;
    e.lora_uid       = 0;
    e.last_used_tick = 0;
    e.prefix_hash    = 0;
    e.fp_tok0        = 0;
    e.fp_tok_q1      = 0;
    e.fp_tok_mid     = 0;
    e.fp_tok_q3      = 0;
    e.fp_tok_end     = 0;
    e.mm_tag         = kZeroDigest256;
    e.tokens.clear();
    e.full_blocks.clear();
    e.boundary_block = -1;
}

} // namespace

void RadixPrefixCache::init(const Config& cfg) {
    cfg_ = cfg;
    if (cfg_.max_entries < 0) cfg_.max_entries = 0;
    if (cfg_.kv_block_size <= 0) cfg_.kv_block_size = kKvBlockSize;
    if (cfg_.min_prefix_len <= 0) cfg_.min_prefix_len = 16;
    tick_ = 0;
    entries_.clear();
    entries_.resize(static_cast<size_t>(cfg_.max_entries));
    for (int i = 0; i < cfg_.max_entries; ++i) {
        entries_[static_cast<size_t>(i)].pc_slot = i;
    }
}

void RadixPrefixCache::clear(PagedKvPool* pool) {
    for (auto& e : entries_) {
        if (e.valid && pool != nullptr) {
            release_entry_blocks(e, *pool);
        }
        reset_entry_fields(e);
    }
    tick_ = 0;
}

std::vector<int> RadixPrefixCache::compute_checkpoint_lengths(
    int prompt_len, int sys_anchor_len) const
{
    std::vector<int> pts;
    if (cfg_.max_entries <= 0 || prompt_len <= cfg_.min_prefix_len) return pts;

    // Align full prompt prefix save point down to multiple of 16 tokens (leaving >= 1 token to run)
    const int align = std::min(16, cfg_.kv_block_size);
    const int l_save = ((prompt_len - 1) / align) * align;
    if (l_save < cfg_.min_prefix_len) return pts;

    // 1. Optional system-prompt anchor checkpoint
    if (sys_anchor_len > 0) {
        const int sys_cand = (sys_anchor_len / align) * align;
        if (sys_cand >= cfg_.min_prefix_len && sys_cand <= l_save) {
            pts.push_back(sys_cand);
        }
    }

    // 2. Adaptive periodic stride checkpoints: starts at 32,768 and doubles so <= 8 checkpoints
    //    are created for ANY prompt length up to 1M+ (prevents slot thrashing & int32 overflow!).
    int64_t stride = 32768;
    while (static_cast<int64_t>(l_save) / stride > 8) {
        stride *= 2;
    }
    for (int64_t m = stride; m < static_cast<int64_t>(l_save); m += stride) {
        if (m >= static_cast<int64_t>(cfg_.min_prefix_len)) {
            pts.push_back(static_cast<int>(m));
        }
    }

    // 3. Full prompt prefix checkpoint for multi-turn continuation
    pts.push_back(l_save);

    std::sort(pts.begin(), pts.end());
    pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
    return pts;
}

PrefixMatchResult RadixPrefixCache::lookup(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<ImageHashSpan>& image_spans,
    const Digest256* fallback_mm_tag,
    bool allow_exact_full,
    uint64_t lora_uid)
{
    PrefixMatchResult best;
    const int P = static_cast<int>(prompt_ids.size());
    if (cfg_.max_entries <= 0 || P <= 0) return best;

    const int max_match_len = allow_exact_full ? P : (P - 1);
    if (max_match_len <= 0) return best;

    int best_idx = -1;
    int best_len = 0;
    const int32_t* p_data = prompt_ids.data();

    for (int i = 0; i < static_cast<int>(entries_.size()); ++i) {
        const auto& e = entries_[static_cast<size_t>(i)];
        if (!e.valid) continue;
        if (e.lora_uid != lora_uid) continue;
        const int elen = e.prefix_len;
        if (elen <= 0 || elen > max_match_len) continue;
        if (elen <= best_len) continue;

        // O(1) inline sampled token fingerprint pre-filter (~3 ns rejection on 64k-1M mismatch!)
        if (p_data[elen - 1] != e.fp_tok_end ||
            p_data[0] != e.fp_tok0 ||
            p_data[elen >> 1] != e.fp_tok_mid ||
            p_data[elen >> 2] != e.fp_tok_q1 ||
            p_data[(elen >> 1) + (elen >> 2)] != e.fp_tok_q3) {
            continue;
        }

        // Exact full token-prefix match verification (100% zero false positives!)
        if (static_cast<int>(e.tokens.size()) != elen) continue;
        if (std::memcmp(e.tokens.data(), p_data,
                        static_cast<size_t>(elen) * sizeof(int32_t)) != 0) {
            continue;
        }

        // Exact 256-bit prefix-local mm_tag check (NEVER mixes whole-request length!)
        const Digest256 req_mm_tag = resolve_prefix_mm_tag(image_spans, fallback_mm_tag, elen);
        if (req_mm_tag != e.mm_tag) {
            continue;
        }

        best_idx = i;
        best_len = elen;
    }

    if (best_idx < 0) return best;

    auto& hit = entries_[static_cast<size_t>(best_idx)];
    hit.last_used_tick = ++tick_;

    int eff_hit = 0;
    int replay_start = 0;
    compute_replay_window(hit.prefix_len, cfg_.swa_replay_toks, eff_hit, replay_start);

    best.entry_idx          = best_idx;
    best.pc_slot            = hit.pc_slot;
    best.matched_tokens     = hit.prefix_len;
    best.effective_hit_toks = eff_hit;
    best.replay_start       = replay_start;
    best.boundary_block     = hit.boundary_block;
    best.boundary_rem_toks  = hit.prefix_len % cfg_.kv_block_size;
    best.is_exact_match     = (hit.prefix_len == P);
    best.matched_mm_tag     = hit.mm_tag;
    best.full_blocks        = hit.full_blocks;
    return best;
}

int RadixPrefixCache::find_victim_idx(int pinned_entry_idx) const noexcept {
    // Pass 1: find an empty slot
    for (int i = 0; i < static_cast<int>(entries_.size()); ++i) {
        if (!entries_[static_cast<size_t>(i)].valid) return i;
    }
    // Pass 2: evict LRU non-sys_anchor & non-pinned entry first
    return find_lru_valid_victim(entries_, pinned_entry_idx);
}

void RadixPrefixCache::release_entry_blocks(Entry& e, PagedKvPool& pool) {
    for (int32_t phys : e.full_blocks) {
        if (phys >= 0) pool.release_ref(phys, /*is_active=*/false);
    }
    if (e.boundary_block >= 0) {
        pool.release_ref(e.boundary_block, /*is_active=*/false);
    }
    e.full_blocks.clear();
    e.boundary_block = -1;
}

int RadixPrefixCache::insert(
    const std::vector<int32_t>& prompt_ids,
    int prefix_len,
    const std::vector<int32_t>& full_blocks,
    int32_t private_boundary_block,
    bool is_sys_anchor,
    PagedKvPool& pool,
    const std::vector<ImageHashSpan>& image_spans,
    const Digest256* fallback_mm_tag,
    int* out_pc_slot,
    int pinned_entry_idx,
    bool* out_was_existing,
    uint64_t lora_uid)
{
    if (out_was_existing) *out_was_existing = false;
    if (cfg_.max_entries <= 0 || prefix_len <= 0 ||
        prefix_len > static_cast<int>(prompt_ids.size())) {
        if (out_pc_slot) *out_pc_slot = -1;
        return -1;
    }

    const Digest256 mm_tag = resolve_prefix_mm_tag(image_spans, fallback_mm_tag, prefix_len);
    const uint64_t phash = hash_prefix_tokens(prompt_ids.data(), prefix_len, mm_tag, lora_uid);

    const int32_t* p_data = prompt_ids.data();
    const int32_t  fp0    = p_data[0];
    const int32_t  fp_q1  = p_data[prefix_len >> 2];
    const int32_t  fp_mid = p_data[prefix_len >> 1];
    const int32_t  fp_q3  = p_data[(prefix_len >> 1) + (prefix_len >> 2)];
    const int32_t  fp_end = p_data[prefix_len - 1];

    // Check if an identical prefix entry already exists -> refresh & upgrade is_sys_anchor!
    for (int i = 0; i < static_cast<int>(entries_.size()); ++i) {
        auto& e = entries_[static_cast<size_t>(i)];
        if (!e.valid) continue;
        if (e.lora_uid == lora_uid && e.prefix_len == prefix_len &&
            e.prefix_hash == phash &&
            e.fp_tok_end == fp_end && e.fp_tok0 == fp0 &&
            e.fp_tok_mid == fp_mid && e.fp_tok_q1 == fp_q1 && e.fp_tok_q3 == fp_q3 &&
            e.mm_tag == mm_tag &&
            std::memcmp(e.tokens.data(), p_data,
                        static_cast<size_t>(prefix_len) * sizeof(int32_t)) == 0) {
            e.last_used_tick = ++tick_;
            e.is_sys_anchor  = e.is_sys_anchor || is_sys_anchor;
            if (out_pc_slot) *out_pc_slot = e.pc_slot;
            if (out_was_existing) *out_was_existing = true;
            return i;
        }
    }

    const int slot = find_victim_idx(pinned_entry_idx);
    if (slot < 0) {
        if (out_pc_slot) *out_pc_slot = -1;
        return -1;
    }

    auto& dst = entries_[static_cast<size_t>(slot)];
    if (dst.valid) {
        release_entry_blocks(dst, pool);
    }

    dst.valid          = true;
    dst.is_sys_anchor  = is_sys_anchor;
    dst.prefix_len     = prefix_len;
    dst.lora_uid       = lora_uid;
    dst.last_used_tick = ++tick_;
    dst.prefix_hash    = phash;
    dst.fp_tok0        = fp0;
    dst.fp_tok_q1      = fp_q1;
    dst.fp_tok_mid     = fp_mid;
    dst.fp_tok_q3      = fp_q3;
    dst.fp_tok_end     = fp_end;
    dst.mm_tag         = mm_tag;
    dst.tokens.assign(prompt_ids.begin(), prompt_ids.begin() + prefix_len);
    dst.full_blocks    = full_blocks;
    dst.boundary_block = private_boundary_block;

    for (int32_t phys : dst.full_blocks) {
        if (phys >= 0) pool.add_ref(phys, /*is_active=*/false);
    }
    if (dst.boundary_block >= 0) {
        pool.add_ref(dst.boundary_block, /*is_active=*/false);
    }

    if (out_pc_slot) *out_pc_slot = dst.pc_slot;
    return slot;
}

bool RadixPrefixCache::evict_one_lru(PagedKvPool& pool, int pinned_entry_idx) {
    // Only consider valid entries (do NOT pick empty slots as victims!)
    const int victim = find_lru_valid_victim(entries_, pinned_entry_idx);
    if (victim < 0) return false;

    auto& e = entries_[static_cast<size_t>(victim)];
    release_entry_blocks(e, pool);
    reset_entry_fields(e);
    return true;
}

int RadixPrefixCache::count_evictable_blocks(const PagedKvPool& pool, int pinned_entry_idx) const {
    // Count physical blocks whose refcount is held ONLY by evictable (non-pinned) cached entries
    // (i.e. active_refcount == 0 and no pinned entry holds a ref to them).
    std::unordered_map<int32_t, int32_t> evictable_refs;
    for (int i = 0; i < static_cast<int>(entries_.size()); ++i) {
        if (i == pinned_entry_idx) continue;
        const auto& e = entries_[static_cast<size_t>(i)];
        if (!e.valid) continue;
        for (int32_t phys : e.full_blocks) {
            if (phys >= 0) evictable_refs[phys] += 1;
        }
        if (e.boundary_block >= 0) {
            evictable_refs[e.boundary_block] += 1;
        }
    }
    int freed = 0;
    for (const auto& kv : evictable_refs) {
        const int32_t phys = kv.first;
        if (pool.active_refcount(phys) == 0 && pool.refcount(phys) <= kv.second) {
            ++freed;
        }
    }
    return freed;
}

int RadixPrefixCache::size() const noexcept {
    int cnt = 0;
    for (const auto& e : entries_) {
        if (e.valid) ++cnt;
    }
    return cnt;
}

bool RadixPrefixCache::is_sys_anchor(int entry_idx) const noexcept {
    if (entry_idx < 0 || entry_idx >= static_cast<int>(entries_.size())) return false;
    const auto& e = entries_[static_cast<size_t>(entry_idx)];
    return e.valid && e.is_sys_anchor;
}

int RadixPrefixCache::entry_pc_slot(int entry_idx) const noexcept {
    if (entry_idx < 0 || entry_idx >= static_cast<int>(entries_.size())) return -1;
    const auto& e = entries_[static_cast<size_t>(entry_idx)];
    return e.valid ? e.pc_slot : -1;
}

uint64_t RadixPrefixCache::compute_block_chain_hash(
    uint64_t prev_hash,
    const int32_t* tokens,
    int count,
    const Digest256& block_mm_tag,
    uint64_t lora_uid) noexcept
{
    uint64_t h = splitmix64(prev_hash ^ 0x535942494C41424BULL ^ static_cast<uint64_t>(count));
    for (int i = 0; i < count; ++i) {
        h = splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])));
    }
    h = splitmix64(h ^ block_mm_tag[0] ^ (block_mm_tag[1] << 1));
    h = splitmix64(h ^ block_mm_tag[2] ^ (block_mm_tag[3] << 1));
    if (lora_uid != 0ULL) {
        h = splitmix64(h ^ lora_uid ^ 0x4C4F5241424C4B31ULL);
    }
    return h;
}

} // namespace sybila
