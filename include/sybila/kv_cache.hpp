#pragma once

#include "sybila/config.hpp"
#include "sybila/types.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#ifndef SYBILA_HIP_STREAM_FALLBACK
#define SYBILA_HIP_STREAM_FALLBACK
typedef struct ihipStream_t* hipStream_t;
#endif
#endif

namespace sybila {

// ============================================================================
// Optional Single-Copy MAP_SHARED /dev/shm ARC Offload with Monotonic D2H WAR Guard
// Fixes Audit Bug D8: injects wait_d2h_before_reuse onto ALL active decode streams!
// Works in pure CPU-only mode (bounce_mb <= 0) for 0%-GPU unit testing!
// ============================================================================

class ShmArcOffload {
public:
    ShmArcOffload();
    ~ShmArcOffload();
    ShmArcOffload(const ShmArcOffload&) = delete;
    ShmArcOffload& operator=(const ShmArcOffload&) = delete;

    bool init(uint64_t cpu_bytes,
              size_t block_payload_bytes,
              int bounce_mb = 32,
              int num_bounce_bufs = 4,
              int gpu0_device_id = 0);
    void shutdown();
    bool enabled() const noexcept { return enabled_; }

    // Lookup hash in ARC cache (promotes on hit, strictly validates 256-bit mm_tag).
    // Returns cpu_block_id >= 0 (pinned!) or -1 on miss.
    int64_t lookup_and_pin(uint64_t block_hash, const Digest256* expected_mm_tag = nullptr);
    void    unpin(int64_t cpu_block_id);
    bool    contains(uint64_t block_hash, const Digest256* expected_mm_tag = nullptr) const;

    // Non-blocking async store: Rank-0 GPU -> Pinned Bounce -> /dev/shm slot.
    // Returns monotonic D2H ticket via `out_ticket` and binds 256-bit `mm_tag`.
    bool enqueue_store_from_gpu0(uint64_t block_hash,
                                 const std::vector<const void*>& gpu0_ptrs,
                                 const std::vector<size_t>& sizes,
                                 hipStream_t compute_stream,
                                 uint64_t* out_ticket = nullptr,
                                 const Digest256* mm_tag = nullptr);

    // WAR Guard: guarantees D2H DMA up to `ticket` completes BEFORE ANY stream in
    // `writer_streams[0..num_streams-1]` (all decode streams: main, aux, main_dec, aux_dec!)
    // can overwrite the source physical GPU block.
    // If num_streams == 0, performs synchronous dma_stream wait.
    void wait_d2h_before_reuse(uint64_t ticket,
                               const hipStream_t* writer_streams = nullptr,
                               int num_streams = 0);

    uint64_t completed_d2h_ticket() const noexcept;
    uint64_t latest_enqueued_d2h_ticket() const noexcept;
    uint64_t war_wait_count() const noexcept;

    // Pure-CPU test hook: hold ticket completion to exercise WAR eviction guard at 0% GPU!
    void set_test_hold_d2h_completion(bool hold);

    // H2D load from unpinned MAP_SHARED /dev/shm -> GPU rank (or host buffer in CPU-only mode)
    bool load_block_to_gpu(int device_id,
                           int64_t cpu_block_id,
                           const std::vector<void*>& dst_ptrs,
                           const std::vector<size_t>& sizes,
                           hipStream_t stream);

    uint64_t blocks_used() const;
    uint64_t blocks_total() const noexcept { return total_cpu_blocks_; }
    uint64_t hit_count() const noexcept { return hits_.load(std::memory_order_relaxed); }

private:
    bool                  enabled_          = false;
    uint64_t              total_cpu_blocks_ = 0;
    size_t                block_bytes_      = 0;
    std::atomic<uint64_t> hits_{0};
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// Unified 1M Paged KV Block Pool (Pure Host Metadata + Refcounts + D2H Tickets)
// Zero GPU dependency in core allocator — GPU upload handled via thin helper!
// ============================================================================

class PagedKvPool {
public:
    PagedKvPool() = default;

    void init(int max_reqs, int max_blocks, int max_blocks_per_req, int block_size = kKvBlockSize);
    void reset_all();

    int max_reqs()           const noexcept { return max_reqs_; }
    int max_blocks()         const noexcept { return max_blocks_; }
    int max_blocks_per_req() const noexcept { return max_blocks_per_req_; }
    int block_size()         const noexcept { return block_size_; }

    int  free_blocks_count() const noexcept;
    int  used_blocks_count() const noexcept { return max_blocks_ - free_blocks_count(); }
    int  active_blocks_count() const noexcept;

    // Exact admission check BEFORE touching/evicting anything in RadixPrefixCache!
    // Prevents un-admittable waiting requests from thrashing LRU prefix cache!
    int  blocks_needed_for_len(int target_len) const noexcept;
    bool can_admit(int needed_blocks, int evictable_prefix_blocks) const noexcept;

    // Refcount operations
    void add_ref(int32_t phys_block, bool is_active);
    void release_ref(int32_t phys_block, bool is_active);
    int32_t refcount(int32_t phys_block) const noexcept;
    int32_t active_refcount(int32_t phys_block) const noexcept;

    // Track monotonic ARC D2H offload ticket on a physical block for WAR-safe reuse
    void     set_block_d2h_ticket(int32_t phys_block, uint64_t ticket) noexcept;
    uint64_t block_d2h_ticket(int32_t phys_block) const noexcept;

    // Allocate 1 free physical block; if none free, invokes `evict_one_cb()` until a block
    // becomes free (or returns -1 if out of memory). Automatically invokes `arc->wait_d2h_before_reuse`
    // across ALL writer_streams if the reused block has a pending D2H ticket!
    int32_t alloc_block(const std::function<bool()>& evict_one_cb = nullptr,
                        ShmArcOffload* arc = nullptr,
                        const hipStream_t* writer_streams = nullptr,
                        int num_writer_streams = 0);

    // Ensure logical blocks [0 .. ceil(target_len/block_size)) are mapped for `req_slot`.
    // Returns false if OOM (rolls back nothing already owned; caller checks can_admit first!).
    bool ensure_blocks_allocated(int req_slot,
                                 int target_len,
                                 const std::function<bool()>& evict_one_cb = nullptr,
                                 ShmArcOffload* arc = nullptr,
                                 const hipStream_t* writer_streams = nullptr,
                                 int num_writer_streams = 0);

    // Attach shared full prefix blocks [0 .. num_full_blocks) + optional private boundary block
    void attach_prefix_blocks(int req_slot,
                              const std::vector<int32_t>& full_blocks,
                              int32_t private_boundary_block = -1);

    void release_slot_blocks(int req_slot);
    void release_all_active_blocks();

    // O(1) return of an unreferenced block obtained via alloc_block() when caller skips add_ref()
    void return_unused_block(int32_t phys_block) noexcept;

    // Dirty-row tracking for incremental pinned block-table H2D uploads
    bool row_dirty_range(int req_slot, int& out_lo, int& out_hi) const noexcept;
    bool has_dirty_rows() const noexcept;
    void clear_row_dirty(int req_slot) noexcept;
    void clear_all_dirty_rows() noexcept;
    void mark_all_rows_dirty() noexcept;

    int32_t  block_at(int req_slot, int logical_idx) const noexcept;
    void     set_block_at(int req_slot, int logical_idx, int32_t phys_block) noexcept;
    int      slot_mapped_blocks(int req_slot) const noexcept;
    int64_t  phys_kv_slot(int req_slot, int pos) const noexcept {
        const int lb = pos / block_size_;
        const int lo = pos % block_size_;
        const int32_t pb = block_at(req_slot, lb);
        if (pb < 0) return -1;
        return static_cast<int64_t>(pb) * static_cast<int64_t>(block_size_) + static_cast<int64_t>(lo);
    }

    const std::vector<int32_t>& host_block_table() const noexcept { return host_block_table_; }
    std::vector<int32_t>&       host_block_table()       noexcept { return host_block_table_; }

private:
    int max_reqs_           = 0;
    int max_blocks_         = 0;
    int max_blocks_per_req_ = 0;
    int block_size_         = kKvBlockSize;
    int next_cursor_        = 0;
    int free_blocks_cnt_    = 0;
    int active_blocks_cnt_  = 0;
    int free_head_          = 0;
    int free_tail_          = 0;
    int free_q_size_        = 0;

    std::vector<int32_t>  host_block_table_;     // [max_reqs * max_blocks_per_req]
    std::vector<int32_t>  block_refcount_;       // [max_blocks] active + cached
    std::vector<int32_t>  active_block_refcount_;// [max_blocks] active only
    std::vector<uint64_t> block_d2h_ticket_;     // [max_blocks] ARC WAR ticket
    std::vector<int32_t>  free_queue_;           // [max_blocks] circular FIFO ring of free blocks
    std::vector<uint8_t>  in_free_queue_;        // [max_blocks] 1 iff currently in free_queue_
    std::vector<int>      slot_mapped_count_;    // [max_reqs] O(1) mapped block count per slot
    std::vector<int>      slot_high_water_;      // [max_reqs] 1 + highest logical idx written >= 0
    std::vector<int>      slot_first_unmapped_;  // [max_reqs] lower bound of first < 0 logical idx
    std::vector<int>      slot_dirty_lo_;        // [max_reqs] inclusive dirty start logical idx
    std::vector<int>      slot_dirty_hi_;        // [max_reqs] exclusive dirty end logical idx

    void    push_free_queue(int32_t phys_block) noexcept;
    int32_t pop_free_queue() noexcept;
    void    mark_range_dirty(int req_slot, int lo, int hi) noexcept;
};

// ============================================================================
// Unified Radix PrefixCache (Pure-CPU Testable + GPU Snapshot Hooks!)
// Features baked in from Line 1:
//   - Prefix-local 256-bit mm_tag (NEVER mixes whole-request length!)
//   - Partial-span replay (exact replay_start & partial image span clipping!)
//   - Adaptive periodic stride checkpoints along long prompts
//   - `is_sys_anchor` eviction protection for system prompts
//   - Private boundary KV block per cached prefix entry (zero mutation aliasing!)
//   - Evictable-block accounting so scheduler NEVER thrashes LRU for un-admittable reqs!
// ============================================================================

struct PrefixMatchResult {
    int       entry_idx          = -1; // cached entry index (or -1 on miss)
    int       pc_slot            = -1; // recurrent snapshot slot (or -1 if none)
    int       matched_tokens     = 0;  // raw token prefix match length
    int       effective_hit_toks = 0;  // tokens skipped (<= matched_tokens after partial-span/SWA replay)
    int       replay_start       = 0;  // token index where prefill resumes (effective_hit_toks)
    int32_t   boundary_block     = -1; // cached entry's private boundary physical block (if partial tail)
    int       boundary_rem_toks  = 0;  // matched_tokens % kv_block_size
    bool      is_exact_match     = false;
    Digest256 matched_mm_tag     = kZeroDigest256;
    std::vector<int32_t> full_blocks;  // shared physical blocks [0 .. full_blocks.size())
};

class RadixPrefixCache {
public:
    struct Config {
        int  max_entries      = 64;
        int  kv_block_size    = kKvBlockSize;
        int  min_prefix_len   = 64;   // minimum tokens to cache
        int  swa_replay_toks  = 0;    // 0 for NemoChonk/Qwen4; 128 for DSV4.1
        bool has_recurrent    = true; // true for NemoChonk/Qwen4 (needs recurrent snapshot slot)
    };

    RadixPrefixCache() = default;

    void init(const Config& cfg);
    void clear(PagedKvPool* pool = nullptr);

    // Compute adaptive periodic checkpoint lengths along a prompt of length `prompt_len`
    // (e.g. system anchor + adaptive stride 256/512/1024/2048/4096 + prompt_len - 1).
    std::vector<int> compute_checkpoint_lengths(int prompt_len, int sys_anchor_len = 0) const;

    // Longest valid prefix match against [0 .. prompt_len - 1] (always leaves >= 1 token to run
    // unless allow_exact_full == true). Validates prefix-local 256-bit mm_tag AND clips partial-span
    // boundaries so we NEVER split inside an image span unless partial-span replay is safe!
    PrefixMatchResult lookup(const std::vector<int32_t>& prompt_ids,
                             const std::vector<ImageHashSpan>& image_spans = {},
                             const Digest256* fallback_mm_tag = nullptr,
                             bool allow_exact_full = false,
                             uint64_t lora_uid = 0);

    // Insert or refresh a cached prefix entry covering prompt_ids[0 .. prefix_len).
    // Returns entry_idx (>= 0) and assigns `out_pc_slot` (recurrent snapshot slot) + retains
    // block refs in `pool` (full blocks + optional private boundary_phys_block).
    int insert(const std::vector<int32_t>& prompt_ids,
               int prefix_len,
               const std::vector<int32_t>& full_blocks,
               int32_t private_boundary_block,
               bool is_sys_anchor,
               PagedKvPool& pool,
               const std::vector<ImageHashSpan>& image_spans = {},
               const Digest256* fallback_mm_tag = nullptr,
               int* out_pc_slot = nullptr,
               int pinned_entry_idx = -1,
               bool* out_was_existing = nullptr,
               uint64_t lora_uid = 0);

    // Evict one lowest-priority LRU entry (prefers non-sys_anchor first, skips pinned_entry_idx).
    // Releases its refcounts in `pool`. Returns true if an entry was evicted.
    bool evict_one_lru(PagedKvPool& pool, int pinned_entry_idx = -1);

    // Count how many physical blocks WOULD become free (refcount dropping to 0) if evictable
    // non-pinned entries were evicted — used for zero-thrash scheduler admission checks!
    int count_evictable_blocks(const PagedKvPool& pool, int pinned_entry_idx = -1) const;

    int  size() const noexcept;
    int  capacity() const noexcept { return cfg_.max_entries; }
    bool is_sys_anchor(int entry_idx) const noexcept;
    int  entry_pc_slot(int entry_idx) const noexcept;

    // 64-bit block chain hash helper (for /dev/shm ARC offload keying!)
    static uint64_t compute_block_chain_hash(uint64_t prev_hash,
                                             const int32_t* tokens,
                                             int count,
                                             const Digest256& block_mm_tag,
                                             uint64_t lora_uid = 0) noexcept;

private:
    struct Entry {
        bool                 valid           = false;
        bool                 is_sys_anchor   = false;
        int                  pc_slot         = -1;
        int                  prefix_len      = 0;
        uint64_t             lora_uid        = 0;
        uint64_t             last_used_tick  = 0;
        uint64_t             prefix_hash     = 0;
        // O(1) inline sampled token fingerprint checked before full std::memcmp
        int32_t              fp_tok0         = 0;
        int32_t              fp_tok_q1       = 0;
        int32_t              fp_tok_mid      = 0;
        int32_t              fp_tok_q3       = 0;
        int32_t              fp_tok_end      = 0;
        Digest256            mm_tag          = kZeroDigest256;
        std::vector<int32_t> tokens;
        std::vector<int32_t> full_blocks;
        int32_t              boundary_block  = -1;
    };

    Config             cfg_;
    uint64_t           tick_ = 0;
    std::vector<Entry> entries_;

    int find_victim_idx(int pinned_entry_idx) const noexcept;
    void release_entry_blocks(Entry& e, PagedKvPool& pool);
};

} // namespace sybila
