#pragma once

// ============================================================================
// sybila_core: Single-Source-of-Truth KV Block Copy & Offload Slice Visitor
// Eliminates duplicated pool lists between `copy_kv_block_rank` and
// `get_block_offload_slices` across all 4 model architectures.
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <vector>

#include <hip/hip_runtime.h>

namespace sybila::models_common {

template <typename ForEachPoolFn>
inline void copy_kv_block_from_pools(int max_blocks,
                                     int src_phys_block,
                                     int dst_phys_block,
                                     hipStream_t stream,
                                     ForEachPoolFn&& for_each_pool) noexcept
{
    if (src_phys_block < 0 || dst_phys_block < 0 || src_phys_block == dst_phys_block) return;
    if (src_phys_block >= max_blocks || dst_phys_block >= max_blocks) return;
    for_each_pool([&](void* pool_base, size_t block_bytes) noexcept {
        if (!pool_base || block_bytes == 0) return;
        auto* p = static_cast<uint8_t*>(pool_base);
        (void)hipMemcpyAsync(
            p + static_cast<size_t>(dst_phys_block) * block_bytes,
            p + static_cast<size_t>(src_phys_block) * block_bytes,
            block_bytes, hipMemcpyDeviceToDevice, stream);
    });
}

template <typename ForEachPoolFn>
inline void collect_kv_offload_slices(int max_blocks,
                                      int phys_block,
                                      std::vector<void*>& out_dev_ptrs,
                                      std::vector<size_t>& out_sizes,
                                      ForEachPoolFn&& for_each_pool)
{
    out_dev_ptrs.clear();
    out_sizes.clear();
    if (phys_block < 0 || phys_block >= max_blocks) return;
    for_each_pool([&](void* pool_base, size_t block_bytes) {
        if (!pool_base || block_bytes == 0) return;
        auto* p = static_cast<uint8_t*>(pool_base);
        out_dev_ptrs.push_back(p + static_cast<size_t>(phys_block) * block_bytes);
        out_sizes.push_back(block_bytes);
    });
}

} // namespace sybila::models_common
