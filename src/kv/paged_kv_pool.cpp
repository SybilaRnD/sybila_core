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

    host_block_table_.assign(
        static_cast<size_t>(max_reqs_) * static_cast<size_t>(max_blocks_per_req_), -1);
    block_refcount_.assign(static_cast<size_t>(max_blocks_), 0);
    active_block_refcount_.assign(static_cast<size_t>(max_blocks_), 0);
    block_d2h_ticket_.assign(static_cast<size_t>(max_blocks_), 0ULL);
}

void PagedKvPool::reset_all() {
    std::fill(host_block_table_.begin(), host_block_table_.end(), -1);
    std::fill(block_refcount_.begin(), block_refcount_.end(), 0);
    std::fill(active_block_refcount_.begin(), active_block_refcount_.end(), 0);
    std::fill(block_d2h_ticket_.begin(), block_d2h_ticket_.end(), 0ULL);
    next_cursor_ = 0;
}

int PagedKvPool::free_blocks_count() const noexcept {
    int cnt = 0;
    for (int b = 0; b < max_blocks_; ++b) {
        if (block_refcount_[static_cast<size_t>(b)] == 0) ++cnt;
    }
    return cnt;
}

int PagedKvPool::active_blocks_count() const noexcept {
    int cnt = 0;
    for (int b = 0; b < max_blocks_; ++b) {
        if (active_block_refcount_[static_cast<size_t>(b)] > 0) ++cnt;
    }
    return cnt;
}

int PagedKvPool::blocks_needed_for_len(int target_len) const noexcept {
    if (target_len <= 0 || block_size_ <= 0) return 0;
    return (target_len - 1) / block_size_ + 1;
}

bool PagedKvPool::can_admit(int needed_blocks, int evictable_prefix_blocks) const noexcept {
    if (needed_blocks <= 0) return true;
    const int avail = free_blocks_count() + std::max(0, evictable_prefix_blocks);
    return needed_blocks <= avail;
}

void PagedKvPool::add_ref(int32_t phys_block, bool is_active) {
    if (phys_block < 0 || phys_block >= max_blocks_) return;
    const size_t idx = static_cast<size_t>(phys_block);
    block_refcount_[idx] += 1;
    if (is_active) {
        active_block_refcount_[idx] += 1;
    }
}

void PagedKvPool::release_ref(int32_t phys_block, bool is_active) {
    if (phys_block < 0 || phys_block >= max_blocks_) return;
    const size_t idx = static_cast<size_t>(phys_block);
    if (block_refcount_[idx] > 0) {
        block_refcount_[idx] -= 1;
    }
    if (is_active && active_block_refcount_[idx] > 0) {
        active_block_refcount_[idx] -= 1;
    }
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

    for (int attempt = 0; attempt < 2; ++attempt) {
        for (int probe = 0; probe < max_blocks_; ++probe) {
            const int cand = (next_cursor_ + probe) % max_blocks_;
            const size_t idx = static_cast<size_t>(cand);
            if (block_refcount_[idx] == 0) {
                next_cursor_ = (cand + 1) % max_blocks_;
                // Enforce monotonic D2H ticket WAR guard across ALL decode streams BEFORE reuse!
                const uint64_t pending_ticket = block_d2h_ticket_[idx];
                if (pending_ticket != 0ULL && arc != nullptr && arc->enabled()) {
                    arc->wait_d2h_before_reuse(pending_ticket, writer_streams, num_writer_streams);
                    block_d2h_ticket_[idx] = 0ULL;
                }
                return static_cast<int32_t>(cand);
            }
        }
        // Pool full: attempt to evict LRU prefix cache entries until a block frees up
        if (!evict_one_cb) break;
        bool freed_any = false;
        while (evict_one_cb()) {
            if (free_blocks_count() > 0) {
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
    const size_t row_base = static_cast<size_t>(req_slot) * static_cast<size_t>(max_blocks_per_req_);

    for (int lb = 0; lb < needed; ++lb) {
        if (host_block_table_[row_base + static_cast<size_t>(lb)] >= 0) continue;
        const int32_t phys = alloc_block(evict_one_cb, arc, writer_streams, num_writer_streams);
        if (phys < 0) {
            return false;
        }
        host_block_table_[row_base + static_cast<size_t>(lb)] = phys;
        add_ref(phys, /*is_active=*/true);
    }
    return true;
}

void PagedKvPool::attach_prefix_blocks(int req_slot,
                                       const std::vector<int32_t>& full_blocks,
                                       int32_t private_boundary_block) {
    if (req_slot < 0 || req_slot >= max_reqs_) return;
    const size_t row_base = static_cast<size_t>(req_slot) * static_cast<size_t>(max_blocks_per_req_);
    const int n_full = std::min(static_cast<int>(full_blocks.size()), max_blocks_per_req_);
    for (int lb = 0; lb < n_full; ++lb) {
        const int32_t phys = full_blocks[static_cast<size_t>(lb)];
        host_block_table_[row_base + static_cast<size_t>(lb)] = phys;
        if (phys >= 0) {
            add_ref(phys, /*is_active=*/true);
        }
    }
    if (private_boundary_block >= 0 && n_full < max_blocks_per_req_) {
        host_block_table_[row_base + static_cast<size_t>(n_full)] = private_boundary_block;
        add_ref(private_boundary_block, /*is_active=*/true);
    }
}

void PagedKvPool::release_slot_blocks(int req_slot) {
    if (req_slot < 0 || req_slot >= max_reqs_) return;
    const size_t row_base = static_cast<size_t>(req_slot) * static_cast<size_t>(max_blocks_per_req_);
    for (int lb = 0; lb < max_blocks_per_req_; ++lb) {
        int32_t& phys = host_block_table_[row_base + static_cast<size_t>(lb)];
        if (phys >= 0) {
            release_ref(phys, /*is_active=*/true);
            phys = -1;
        }
    }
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
    host_block_table_[
        static_cast<size_t>(req_slot) * static_cast<size_t>(max_blocks_per_req_) +
        static_cast<size_t>(logical_idx)] = phys_block;
}

int PagedKvPool::slot_mapped_blocks(int req_slot) const noexcept {
    if (req_slot < 0 || req_slot >= max_reqs_) return 0;
    const size_t row_base = static_cast<size_t>(req_slot) * static_cast<size_t>(max_blocks_per_req_);
    int cnt = 0;
    for (int lb = 0; lb < max_blocks_per_req_; ++lb) {
        if (host_block_table_[row_base + static_cast<size_t>(lb)] >= 0) {
            ++cnt;
        }
    }
    return cnt;
}

} // namespace sybila
