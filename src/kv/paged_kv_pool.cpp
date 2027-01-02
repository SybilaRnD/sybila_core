#include "sybila/kv_cache.hpp"

#include <algorithm>
#include <cassert>

namespace sybila {

void PagedKvPool::init(int max_reqs, int max_blocks, int max_blocks_per_req, int block_size) {
    max_reqs_           = std::max(1, max_reqs);
    max_blocks_         = std::max(1, max_blocks);
    max_blocks_per_req_ = std::max(1, max_blocks_per_req);
    block_size_         = std::max(1, block_size);
    next_cursor_        = 0;
    free_blocks_cnt_    = max_blocks_;
    active_blocks_cnt_  = 0;
    free_head_          = 0;
    free_tail_          = 0;
    free_q_size_        = max_blocks_;

    host_block_table_.assign(
        static_cast<size_t>(max_reqs_) * static_cast<size_t>(max_blocks_per_req_), -1);
    block_refcount_.assign(static_cast<size_t>(max_blocks_), 0);
    active_block_refcount_.assign(static_cast<size_t>(max_blocks_), 0);
    block_d2h_ticket_.assign(static_cast<size_t>(max_blocks_), 0ULL);

    free_queue_.resize(static_cast<size_t>(max_blocks_));
    for (int b = 0; b < max_blocks_; ++b) {
        free_queue_[static_cast<size_t>(b)] = static_cast<int32_t>(b);
    }
    in_free_queue_.assign(static_cast<size_t>(max_blocks_), 1u);

    slot_mapped_count_.assign(static_cast<size_t>(max_reqs_), 0);
    slot_high_water_.assign(static_cast<size_t>(max_reqs_), 0);
    slot_first_unmapped_.assign(static_cast<size_t>(max_reqs_), 0);
    slot_dirty_lo_.assign(static_cast<size_t>(max_reqs_), 0);
    slot_dirty_hi_.assign(static_cast<size_t>(max_reqs_), max_blocks_per_req_);
}

void PagedKvPool::reset_all() {
    std::fill(host_block_table_.begin(), host_block_table_.end(), -1);
    std::fill(block_refcount_.begin(), block_refcount_.end(), 0);
    std::fill(active_block_refcount_.begin(), active_block_refcount_.end(), 0);
    std::fill(block_d2h_ticket_.begin(), block_d2h_ticket_.end(), 0ULL);
    next_cursor_       = 0;
    free_blocks_cnt_   = max_blocks_;
    active_blocks_cnt_ = 0;
    free_head_         = 0;
    free_tail_         = 0;
    free_q_size_       = max_blocks_;
    for (int b = 0; b < max_blocks_; ++b) {
        free_queue_[static_cast<size_t>(b)] = static_cast<int32_t>(b);
    }
    std::fill(in_free_queue_.begin(), in_free_queue_.end(), 1u);
    std::fill(slot_mapped_count_.begin(), slot_mapped_count_.end(), 0);
    std::fill(slot_high_water_.begin(), slot_high_water_.end(), 0);
    std::fill(slot_first_unmapped_.begin(), slot_first_unmapped_.end(), 0);
    std::fill(slot_dirty_lo_.begin(), slot_dirty_lo_.end(), 0);
    std::fill(slot_dirty_hi_.begin(), slot_dirty_hi_.end(), max_blocks_per_req_);
}

void PagedKvPool::push_free_queue(int32_t phys_block) noexcept {
    if (phys_block < 0 || phys_block >= max_blocks_) return;
    const size_t idx = static_cast<size_t>(phys_block);
    if (in_free_queue_[idx] != 0u) return;
    free_queue_[static_cast<size_t>(free_tail_)] = phys_block;
    free_tail_ = (free_tail_ + 1 == max_blocks_) ? 0 : (free_tail_ + 1);
    ++free_q_size_;
    in_free_queue_[idx] = 1u;
}

int32_t PagedKvPool::pop_free_queue() noexcept {
    const int32_t b = free_queue_[static_cast<size_t>(free_head_)];
    free_head_ = (free_head_ + 1 == max_blocks_) ? 0 : (free_head_ + 1);
    --free_q_size_;
    in_free_queue_[static_cast<size_t>(b)] = 0u;
    return b;
}

void PagedKvPool::mark_range_dirty(int req_slot, int lo, int hi) noexcept {
    if (req_slot < 0 || req_slot >= max_reqs_ || lo >= hi) return;
    const size_t s = static_cast<size_t>(req_slot);
    if (slot_dirty_lo_[s] >= slot_dirty_hi_[s]) {
        slot_dirty_lo_[s] = lo;
        slot_dirty_hi_[s] = hi;
    } else {
        if (lo < slot_dirty_lo_[s]) slot_dirty_lo_[s] = lo;
        if (hi > slot_dirty_hi_[s]) slot_dirty_hi_[s] = hi;
    }
}

int PagedKvPool::free_blocks_count() const noexcept {
    return free_blocks_cnt_;
}

int PagedKvPool::active_blocks_count() const noexcept {
    return active_blocks_cnt_;
}

int PagedKvPool::blocks_needed_for_len(int target_len) const noexcept {
    if (target_len <= 0 || block_size_ <= 0) return 0;
    return (target_len - 1) / block_size_ + 1;
}

bool PagedKvPool::can_admit(int needed_blocks, int evictable_prefix_blocks) const noexcept {
    if (needed_blocks <= 0) return true;
    const int avail = free_blocks_cnt_ + std::max(0, evictable_prefix_blocks);
    return needed_blocks <= avail;
}

void PagedKvPool::add_ref(int32_t phys_block, bool is_active) {
    if (phys_block < 0 || phys_block >= max_blocks_) return;
    const size_t idx = static_cast<size_t>(phys_block);
    if (block_refcount_[idx] == 0) {
        --free_blocks_cnt_;
    }
    block_refcount_[idx] += 1;
    if (is_active) {
        if (active_block_refcount_[idx] == 0) {
            ++active_blocks_cnt_;
        }
        active_block_refcount_[idx] += 1;
    }
}

void PagedKvPool::release_ref(int32_t phys_block, bool is_active) {
    if (phys_block < 0 || phys_block >= max_blocks_) return;
    const size_t idx = static_cast<size_t>(phys_block);
    if (block_refcount_[idx] > 0) {
        block_refcount_[idx] -= 1;
        if (block_refcount_[idx] == 0) {
            ++free_blocks_cnt_;
            push_free_queue(phys_block);
        }
    }
    if (is_active && active_block_refcount_[idx] > 0) {
        active_block_refcount_[idx] -= 1;
        if (active_block_refcount_[idx] == 0) {
            --active_blocks_cnt_;
        }
    }
}

void PagedKvPool::return_unused_block(int32_t phys_block) noexcept {
    if (phys_block < 0 || phys_block >= max_blocks_) return;
    if (block_refcount_[static_cast<size_t>(phys_block)] == 0) {
        push_free_queue(phys_block);
    }
}

bool PagedKvPool::row_dirty_range(int req_slot, int& out_lo, int& out_hi) const noexcept {
    if (req_slot < 0 || req_slot >= max_reqs_) {
        out_lo = 0;
        out_hi = 0;
        return false;
    }
    const size_t s = static_cast<size_t>(req_slot);
    out_lo = slot_dirty_lo_[s];
    out_hi = slot_dirty_hi_[s];
    return out_lo < out_hi;
}

bool PagedKvPool::has_dirty_rows() const noexcept {
    for (int r = 0; r < max_reqs_; ++r) {
        const size_t s = static_cast<size_t>(r);
        if (slot_dirty_lo_[s] < slot_dirty_hi_[s]) return true;
    }
    return false;
}

void PagedKvPool::clear_row_dirty(int req_slot) noexcept {
    if (req_slot < 0 || req_slot >= max_reqs_) return;
    const size_t s = static_cast<size_t>(req_slot);
    slot_dirty_lo_[s] = 0;
    slot_dirty_hi_[s] = 0;
}

void PagedKvPool::clear_all_dirty_rows() noexcept {
    std::fill(slot_dirty_lo_.begin(), slot_dirty_lo_.end(), 0);
    std::fill(slot_dirty_hi_.begin(), slot_dirty_hi_.end(), 0);
}

void PagedKvPool::mark_all_rows_dirty() noexcept {
    std::fill(slot_dirty_lo_.begin(), slot_dirty_lo_.end(), 0);
    std::fill(slot_dirty_hi_.begin(), slot_dirty_hi_.end(), max_blocks_per_req_);
}

int32_t PagedKvPool::refcount(int32_t phys_block) const noexcept {
    if (phys_block < 0 || phys_block >= max_blocks_) return 0;
    return block_refcount_[static_cast<size_t>(phys_block)];
}

int32_t PagedKvPool::active_refcount(int32_t phys_block) const noexcept {
    if (phys_block < 0 || phys_block >= max_blocks_) return 0;
    return active_block_refcount_[static_cast<size_t>(phys_block)];
}

void PagedKvPool::set_block_d2h_ticket(int32_t phys_block, uint64_t ticket) noexcept {
    if (phys_block < 0 || phys_block >= max_blocks_) return;
    const size_t idx = static_cast<size_t>(phys_block);
    if (ticket > block_d2h_ticket_[idx]) {
        block_d2h_ticket_[idx] = ticket;
    }
}

uint64_t PagedKvPool::block_d2h_ticket(int32_t phys_block) const noexcept {
    if (phys_block < 0 || phys_block >= max_blocks_) return 0ULL;
    return block_d2h_ticket_[static_cast<size_t>(phys_block)];
}

int32_t PagedKvPool::alloc_block(const std::function<bool()>& evict_one_cb,
                                 ShmArcOffload* arc,
                                 const hipStream_t* writer_streams,
                                 int num_writer_streams) {
    if (max_blocks_ <= 0) return -1;

    auto try_pop_free = [&]() -> int32_t {
        while (free_q_size_ > 0) {
            const int32_t cand = pop_free_queue();
            if (block_refcount_[static_cast<size_t>(cand)] == 0) {
                return cand;
            }
        }
        // Self-healing fallback when unreferenced alloc_block() calls drained the FIFO ring
        // while free_blocks_cnt_ > 0 (preserves 100% compatibility with tests/callers).
        if (free_blocks_cnt_ > 0) {
            for (int probe = 0; probe < max_blocks_; ++probe) {
                const int cand = (next_cursor_ + probe) % max_blocks_;
                if (block_refcount_[static_cast<size_t>(cand)] == 0) {
                    push_free_queue(static_cast<int32_t>(cand));
                }
            }
            if (free_q_size_ > 0) {
                const int32_t cand = pop_free_queue();
                next_cursor_ = (cand + 1) % max_blocks_;
                return cand;
            }
        }
        return -1;
    };

    for (int attempt = 0; attempt < 2; ++attempt) {
        const int32_t cand = (free_blocks_cnt_ > 0) ? try_pop_free() : -1;
        if (cand >= 0) {
            const size_t idx = static_cast<size_t>(cand);
            // Enforce monotonic D2H ticket WAR guard across ALL decode streams BEFORE reuse!
            const uint64_t pending_ticket = block_d2h_ticket_[idx];
            if (pending_ticket != 0ULL && arc != nullptr && arc->enabled()) {
                arc->wait_d2h_before_reuse(pending_ticket, writer_streams, num_writer_streams);
                block_d2h_ticket_[idx] = 0ULL;
            }
            return cand;
        }
        // Pool full: attempt to evict LRU prefix cache entries until a block frees up
        if (!evict_one_cb) break;
        bool freed_any = false;
        while (evict_one_cb()) {
            if (free_blocks_cnt_ > 0) {
                freed_any = true;
                break;
            }
        }
        if (!freed_any) break;
    }
    return -1;
}

bool PagedKvPool::ensure_blocks_allocated(int req_slot,
                                          int target_len,
                                          const std::function<bool()>& evict_one_cb,
                                          ShmArcOffload* arc,
                                          const hipStream_t* writer_streams,
                                          int num_writer_streams) {
    if (req_slot < 0 || req_slot >= max_reqs_) return false;
    const int needed = blocks_needed_for_len(target_len);
    if (needed > max_blocks_per_req_) return false;
    const size_t s = static_cast<size_t>(req_slot);
    const int start_lb = slot_first_unmapped_[s];
    if (start_lb >= needed) return true;

    const size_t row_base = s * static_cast<size_t>(max_blocks_per_req_);
    int first_new = -1;
    int last_new  = -1;

    for (int lb = start_lb; lb < needed; ++lb) {
        if (host_block_table_[row_base + static_cast<size_t>(lb)] >= 0) continue;
        const int32_t phys = alloc_block(evict_one_cb, arc, writer_streams, num_writer_streams);
        if (phys < 0) {
            if (first_new >= 0) {
                mark_range_dirty(req_slot, first_new, last_new + 1);
            }
            slot_first_unmapped_[s] = lb;
            return false;
        }
        host_block_table_[row_base + static_cast<size_t>(lb)] = phys;
        add_ref(phys, /*is_active=*/true);
        slot_mapped_count_[s] += 1;
        if (lb + 1 > slot_high_water_[s]) slot_high_water_[s] = lb + 1;
        if (first_new < 0) first_new = lb;
        last_new = lb;
    }
    if (first_new >= 0) {
        mark_range_dirty(req_slot, first_new, last_new + 1);
    }
    slot_first_unmapped_[s] = needed;
    return true;
}

void PagedKvPool::attach_prefix_blocks(int req_slot,
                                       const std::vector<int32_t>& full_blocks,
                                       int32_t private_boundary_block) {
    if (req_slot < 0 || req_slot >= max_reqs_) return;
    const size_t s = static_cast<size_t>(req_slot);
    const size_t row_base = s * static_cast<size_t>(max_blocks_per_req_);
    const int n_full = std::min(static_cast<int>(full_blocks.size()), max_blocks_per_req_);
    bool all_contig_mapped = (slot_first_unmapped_[s] == 0);
    for (int lb = 0; lb < n_full; ++lb) {
        const int32_t phys = full_blocks[static_cast<size_t>(lb)];
        int32_t& cell = host_block_table_[row_base + static_cast<size_t>(lb)];
        const bool was_mapped = (cell >= 0);
        const bool now_mapped = (phys >= 0);
        cell = phys;
        if (was_mapped != now_mapped) {
            slot_mapped_count_[s] += now_mapped ? 1 : -1;
        }
        if (now_mapped) {
            add_ref(phys, /*is_active=*/true);
            if (lb + 1 > slot_high_water_[s]) slot_high_water_[s] = lb + 1;
        } else {
            all_contig_mapped = false;
            if (lb < slot_first_unmapped_[s]) slot_first_unmapped_[s] = lb;
        }
    }
    int dirty_end = n_full;
    if (private_boundary_block >= 0 && n_full < max_blocks_per_req_) {
        int32_t& cell = host_block_table_[row_base + static_cast<size_t>(n_full)];
        if (cell < 0) slot_mapped_count_[s] += 1;
        cell = private_boundary_block;
        add_ref(private_boundary_block, /*is_active=*/true);
        if (n_full + 1 > slot_high_water_[s]) slot_high_water_[s] = n_full + 1;
        dirty_end = n_full + 1;
    }
    if (all_contig_mapped && dirty_end > slot_first_unmapped_[s]) {
        slot_first_unmapped_[s] = dirty_end;
    }
    if (dirty_end > 0) {
        mark_range_dirty(req_slot, 0, dirty_end);
    }
}

void PagedKvPool::release_slot_blocks(int req_slot) {
    if (req_slot < 0 || req_slot >= max_reqs_) return;
    const size_t s = static_cast<size_t>(req_slot);
    const int hw = slot_high_water_[s];
    if (hw <= 0) {
        slot_mapped_count_[s]   = 0;
        slot_first_unmapped_[s] = 0;
        return;
    }
    const size_t row_base = s * static_cast<size_t>(max_blocks_per_req_);
    for (int lb = 0; lb < hw; ++lb) {
        int32_t& phys = host_block_table_[row_base + static_cast<size_t>(lb)];
        if (phys >= 0) {
            release_ref(phys, /*is_active=*/true);
            phys = -1;
        }
    }
    mark_range_dirty(req_slot, 0, hw);
    slot_mapped_count_[s]   = 0;
    slot_high_water_[s]     = 0;
    slot_first_unmapped_[s] = 0;
}

void PagedKvPool::release_all_active_blocks() {
    for (int s = 0; s < max_reqs_; ++s) {
        release_slot_blocks(s);
    }
}

int32_t PagedKvPool::block_at(int req_slot, int logical_idx) const noexcept {
    if (req_slot < 0 || req_slot >= max_reqs_ ||
        logical_idx < 0 || logical_idx >= max_blocks_per_req_) {
        return -1;
    }
    return host_block_table_[
        static_cast<size_t>(req_slot) * static_cast<size_t>(max_blocks_per_req_) +
        static_cast<size_t>(logical_idx)];
}

void PagedKvPool::set_block_at(int req_slot, int logical_idx, int32_t phys_block) noexcept {
    if (req_slot < 0 || req_slot >= max_reqs_ ||
        logical_idx < 0 || logical_idx >= max_blocks_per_req_) {
        return;
    }
    const size_t s = static_cast<size_t>(req_slot);
    int32_t& cell = host_block_table_[
        s * static_cast<size_t>(max_blocks_per_req_) + static_cast<size_t>(logical_idx)];
    const bool was_mapped = (cell >= 0);
    const bool now_mapped = (phys_block >= 0);
    cell = phys_block;
    if (was_mapped != now_mapped) {
        slot_mapped_count_[s] += now_mapped ? 1 : -1;
    }
    if (now_mapped) {
        if (logical_idx + 1 > slot_high_water_[s]) slot_high_water_[s] = logical_idx + 1;
    } else {
        if (logical_idx < slot_first_unmapped_[s]) slot_first_unmapped_[s] = logical_idx;
    }
    mark_range_dirty(req_slot, logical_idx, logical_idx + 1);
}

int PagedKvPool::slot_mapped_blocks(int req_slot) const noexcept {
    if (req_slot < 0 || req_slot >= max_reqs_) return 0;
    return slot_mapped_count_[static_cast<size_t>(req_slot)];
}

} // namespace sybila
