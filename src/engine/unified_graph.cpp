#include "sybila/engine.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

namespace sybila {
namespace unified_graph_detail {

constexpr uint64_t kEmptyPackedKey = 0ULL;
constexpr uint64_t kKeyOccupiedBit = 1ULL << 63;
constexpr uint64_t kKeyOverflowBit = 1ULL << 62;
constexpr uint64_t kKeyHasLoraBit  = 1ULL << 41;

// Compact lossless 64-bit packing for UnifiedGraphKey on its full valid runtime domain:
//   bits [0..15]  : num_reqs         (0..65535)
//   bits [16..23] : spec_k           (0..255)
//   bits [24..27] : sparse_mode      (0..15)
//   bits [28..35] : pp_stage + 1     (0..255, covering pp_stage in -1..254)
//   bit  36       : use_rope_delta
//   bit  37       : stochastic_mode
//   bit  38       : track_a_cumask
//   bit  39       : apply_logit_bias
//   bit  40       : skip_spec_draft
//   bit  41       : has_lora
//   bit  62       : overflow flag (0 = exact bijective key, 1 = out-of-range fallback hash)
//   bit  63       : occupied flag (always 1 -> 0ULL is strictly reserved for empty slots)
inline uint64_t pack_unified_graph_key(const UnifiedGraphKey& k) noexcept {
    const uint64_t lora_bit = k.has_lora ? kKeyHasLoraBit : 0ULL;
    const bool in_range =
        (k.num_reqs >= 0 && k.num_reqs <= 0xFFFF) &&
        (k.spec_k >= 0 && k.spec_k <= 0xFF) &&
        (k.sparse_mode >= 0 && k.sparse_mode <= 0xF) &&
        (k.pp_stage >= -1 && k.pp_stage <= 0xFE);

    if (in_range) {
        return kKeyOccupiedBit |
               static_cast<uint64_t>(k.num_reqs) |
               (static_cast<uint64_t>(k.spec_k) << 16) |
               (static_cast<uint64_t>(k.sparse_mode) << 24) |
               (static_cast<uint64_t>(k.pp_stage + 1) << 28) |
               (k.use_rope_delta   ? (1ULL << 36) : 0ULL) |
               (k.stochastic_mode  ? (1ULL << 37) : 0ULL) |
               (k.track_a_cumask   ? (1ULL << 38) : 0ULL) |
               (k.apply_logit_bias ? (1ULL << 39) : 0ULL) |
               (k.skip_spec_draft  ? (1ULL << 40) : 0ULL) |
               lora_bit;
    }

    // Defensive fallback for synthetic out-of-range keys: preserve has_lora bit and compare full_key
    uint64_t h = splitmix64(static_cast<uint64_t>(static_cast<uint32_t>(k.num_reqs)));
    h = splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(k.spec_k)));
    h = splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(k.sparse_mode)));
    h = splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(k.pp_stage)));
    const uint64_t flags =
        (k.use_rope_delta   ? 1ULL  : 0ULL) |
        (k.stochastic_mode  ? 2ULL  : 0ULL) |
        (k.track_a_cumask   ? 4ULL  : 0ULL) |
        (k.apply_logit_bias ? 8ULL  : 0ULL) |
        (k.skip_spec_draft  ? 16ULL : 0ULL) |
        (k.has_lora         ? 32ULL : 0ULL);
    h = splitmix64(h ^ (flags * 0x9E3779B97F4A7C15ULL));
    constexpr uint64_t kPayloadMask = ~(kKeyOccupiedBit | kKeyOverflowBit | kKeyHasLoraBit);
    return kKeyOccupiedBit | kKeyOverflowBit | lora_bit | (h & kPayloadMask);
}

inline uint64_t hash_packed_graph_key(uint64_t packed) noexcept {
    return splitmix64(packed);
}

inline bool packed_key_has_lora(uint64_t packed) noexcept {
    return (packed & kKeyHasLoraBit) != 0ULL;
}

// Compact SoA open-addressed linear-probe cache with O(1) lookup, zero heap allocation on
// lookup/replay, and Knuth Algorithm R backward-shift deletion (zero tombstones ever!).
template <typename Value>
class FlatGraphTable {
public:
    static constexpr size_t kInitialCapacity = 64;

    FlatGraphTable() {
        allocate_empty(kInitialCapacity);
    }

    size_t size()     const noexcept { return size_; }
    size_t capacity() const noexcept { return packed_keys_.size(); }
    bool   empty()    const noexcept { return size_ == 0; }

    const Value* find(const UnifiedGraphKey& key) const noexcept {
        if (size_ == 0 || packed_keys_.empty()) return nullptr;
        const uint64_t pk   = pack_unified_graph_key(key);
        const size_t   mask = mask_;
        size_t idx = static_cast<size_t>(hash_packed_graph_key(pk)) & mask;
        for (;;) {
            const uint64_t slot_pk = packed_keys_[idx];
            if (slot_pk == kEmptyPackedKey) return nullptr;
            if (slot_pk == pk &&
                ((pk & kKeyOverflowBit) == 0ULL || full_keys_[idx] == key)) {
                return &values_[idx];
            }
            idx = (idx + 1) & mask;
        }
    }

    Value* find(const UnifiedGraphKey& key) noexcept {
        return const_cast<Value*>(static_cast<const FlatGraphTable*>(this)->find(key));
    }

    Value* insert_or_assign(const UnifiedGraphKey& key, Value&& val) {
        if (packed_keys_.empty()) {
            allocate_empty(kInitialCapacity);
        } else if ((size_ + 1) * 10 > packed_keys_.size() * 7) {
            rehash(packed_keys_.size() * 2);
        }

        const uint64_t pk   = pack_unified_graph_key(key);
        const size_t   mask = mask_;
        size_t idx = static_cast<size_t>(hash_packed_graph_key(pk)) & mask;
        for (;;) {
            const uint64_t slot_pk = packed_keys_[idx];
            if (slot_pk == kEmptyPackedKey) {
                packed_keys_[idx] = pk;
                full_keys_[idx]   = key;
                values_[idx]      = std::move(val);
                ++size_;
                return &values_[idx];
            }
            if (slot_pk == pk &&
                ((pk & kKeyOverflowBit) == 0ULL || full_keys_[idx] == key)) {
                values_[idx] = std::move(val);
                return &values_[idx];
            }
            idx = (idx + 1) & mask;
        }
    }

    template <typename Pred>
    bool any_match(Pred&& pred) const noexcept {
        if (size_ == 0) return false;
        const size_t cap = packed_keys_.size();
        for (size_t i = 0; i < cap; ++i) {
            const uint64_t pk = packed_keys_[i];
            if (pk != kEmptyPackedKey && pred(pk, full_keys_[i])) {
                return true;
            }
        }
        return false;
    }

    template <typename Fn>
    void for_each_value(Fn&& fn) {
        if (size_ == 0) return;
        const size_t cap = packed_keys_.size();
        for (size_t i = 0; i < cap; ++i) {
            if (packed_keys_[i] != kEmptyPackedKey) {
                fn(values_[i]);
            }
        }
    }

    template <typename Pred, typename OnErase>
    void erase_if(Pred&& pred, OnErase&& on_erase) {
        if (size_ == 0 || packed_keys_.empty()) return;
        const size_t cap = packed_keys_.size();
        size_t idx = 0;
        while (idx < cap) {
            const uint64_t pk = packed_keys_[idx];
            if (pk != kEmptyPackedKey && pred(pk, full_keys_[idx])) {
                on_erase(values_[idx]);
                erase_slot_at(idx);
                // Re-check `idx` because backward-shift may move an unvisited entry into `idx`.
                continue;
            }
            ++idx;
        }
    }

    void clear() noexcept {
        if (size_ == 0) return;
        const size_t cap = packed_keys_.size();
        for (size_t i = 0; i < cap; ++i) {
            if (packed_keys_[i] != kEmptyPackedKey) {
                packed_keys_[i] = kEmptyPackedKey;
                full_keys_[i]   = UnifiedGraphKey{};
                values_[i]      = Value{};
            }
        }
        size_ = 0;
    }

private:
    void allocate_empty(size_t cap) {
        packed_keys_.assign(cap, kEmptyPackedKey);
        full_keys_.assign(cap, UnifiedGraphKey{});
        values_.resize(cap);
        mask_ = cap - 1;
        size_ = 0;
    }

    void rehash(size_t new_cap) {
        std::vector<uint64_t>        old_pks  = std::move(packed_keys_);
        std::vector<UnifiedGraphKey> old_keys = std::move(full_keys_);
        std::vector<Value>           old_vals = std::move(values_);

        allocate_empty(new_cap);
        const size_t mask    = mask_;
        const size_t old_cap = old_pks.size();
        for (size_t i = 0; i < old_cap; ++i) {
            const uint64_t pk = old_pks[i];
            if (pk == kEmptyPackedKey) continue;
            size_t idx = static_cast<size_t>(hash_packed_graph_key(pk)) & mask;
            while (packed_keys_[idx] != kEmptyPackedKey) {
                idx = (idx + 1) & mask;
            }
            packed_keys_[idx] = pk;
            full_keys_[idx]   = old_keys[i];
            values_[idx]      = std::move(old_vals[i]);
            ++size_;
        }
    }

    void erase_slot_at(size_t del_idx) noexcept {
        const size_t mask = mask_;
        size_t hole = del_idx;
        size_t scan = (hole + 1) & mask;
        while (packed_keys_[scan] != kEmptyPackedKey) {
            const size_t natural =
                static_cast<size_t>(hash_packed_graph_key(packed_keys_[scan])) & mask;
            if (((hole - natural) & mask) < ((scan - natural) & mask)) {
                packed_keys_[hole] = packed_keys_[scan];
                full_keys_[hole]   = full_keys_[scan];
                values_[hole]      = std::move(values_[scan]);
                hole               = scan;
            }
            scan = (scan + 1) & mask;
        }
        packed_keys_[hole] = kEmptyPackedKey;
        full_keys_[hole]   = UnifiedGraphKey{};
        values_[hole]      = Value{};
        --size_;
    }

    std::vector<uint64_t>        packed_keys_;
    std::vector<UnifiedGraphKey> full_keys_;
    std::vector<Value>           values_;
    size_t                       mask_ = 0;
    size_t                       size_ = 0;
};

} // namespace unified_graph_detail
} // namespace sybila

#ifndef SYBILA_UNIFIED_GRAPH_DETAIL_ONLY

namespace sybila {

namespace {

struct CapturedGraphEntry {
    int            pp_stage      = -1; // -1 = all ranks; >= 0 = per-stage subset
    hipGraphExec_t execs[kMaxTp] = {};
};

inline void sync_target_streams(GpuContext& ctx, int pp_stage) {
    auto sync_rank = [&](int rank) {
        if (ctx.main_streams[rank]) (void)hipStreamSynchronize(ctx.main_streams[rank]);
        if (ctx.aux_streams[rank])  (void)hipStreamSynchronize(ctx.aux_streams[rank]);
        if (ctx.track_a_streams_ready) {
            if (ctx.main_dec_streams[rank]) (void)hipStreamSynchronize(ctx.main_dec_streams[rank]);
            if (ctx.mhc_dec_streams[rank])  (void)hipStreamSynchronize(ctx.mhc_dec_streams[rank]);
            if (ctx.aux_dec_streams[rank])  (void)hipStreamSynchronize(ctx.aux_dec_streams[rank]);
        }
    };
    if (pp_stage >= 0) {
        ctx.parallel_for_stage(pp_stage, sync_rank);
    } else {
        ctx.parallel_for_ranks(sync_rank);
    }
}

inline void destroy_entry_execs(GpuContext& ctx, CapturedGraphEntry& entry) {
    auto destroy_rank = [&](int rank) {
        if (!entry.execs[rank]) return;
        const int dev = ctx.cfg.device_ids[static_cast<size_t>(rank)];
        (void)hipSetDevice(dev);
        (void)hipGraphExecDestroy(entry.execs[rank]);
        entry.execs[rank] = nullptr;
    };
    if (entry.pp_stage >= 0) {
        ctx.parallel_for_stage(entry.pp_stage, destroy_rank);
    } else {
        ctx.parallel_for_ranks(destroy_rank);
    }
    entry.pp_stage = -1;
}

} // namespace

struct UnifiedGraphCache::Impl {
    unified_graph_detail::FlatGraphTable<CapturedGraphEntry> table;

    CapturedGraphEntry* capture_and_insert(
        GpuContext& ctx,
        const UnifiedGraphKey& key,
        const std::function<void(int rank)>& record_rank_fn)
    {
        // Synchronize target ranks cleanly once on cold capture miss (NEVER on replay!)
        sync_target_streams(ctx, key.pp_stage);

        CapturedGraphEntry entry{};
        entry.pp_stage = key.pp_stage;
        std::atomic<bool> cap_ok{true};

        auto capture_rank = [&](int rank) {
            const hipStream_t stream = ctx.decode_stream(rank, key.track_a_cumask);
            if (hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed) != hipSuccess) {
                cap_ok.store(false, std::memory_order_relaxed);
                return;
            }
            record_rank_fn(rank);

            hipGraph_t graph = nullptr;
            const hipError_t end_err = hipStreamEndCapture(stream, &graph);
            if (end_err != hipSuccess || graph == nullptr) {
                if (graph) (void)hipGraphDestroy(graph);
                cap_ok.store(false, std::memory_order_relaxed);
                return;
            }

            const hipError_t inst_err =
                hipGraphInstantiate(&entry.execs[rank], graph, nullptr, nullptr, 0);
            // Template hipGraph_t is independent of hipGraphExec_t and no longer needed.
            (void)hipGraphDestroy(graph);
            graph = nullptr;

            if (inst_err != hipSuccess || entry.execs[rank] == nullptr) {
                cap_ok.store(false, std::memory_order_relaxed);
                return;
            }

            // Pre-upload executable graph / AQL packet buffers to GPU immediately during
            // capture/warmup so the first real decode step has ZERO lazy upload stall!
            const hipError_t up_err = hipGraphUpload(entry.execs[rank], stream);
            if (up_err != hipSuccess && up_err != hipErrorNotSupported) {
                cap_ok.store(false, std::memory_order_relaxed);
                return;
            }
        };

        if (key.pp_stage >= 0) {
            ctx.parallel_for_stage(key.pp_stage, capture_rank);
        } else {
            ctx.parallel_for_ranks(capture_rank);
        }

        if (!cap_ok.load(std::memory_order_relaxed)) {
            std::fprintf(stderr,
                "[sybila] WARNING: Unified HIPGraph capture failed for (B=%d K=%d sparse=%d stoch=%d bias=%d skip_draft=%d lora=%d stage=%d); falling back to eager\n",
                key.num_reqs, key.spec_k, key.sparse_mode, key.stochastic_mode ? 1 : 0,
                key.apply_logit_bias ? 1 : 0, key.skip_spec_draft ? 1 : 0,
                key.has_lora ? 1 : 0, key.pp_stage);
            sync_target_streams(ctx, key.pp_stage);
            destroy_entry_execs(ctx, entry);
            return nullptr;
        }

        return table.insert_or_assign(key, std::move(entry));
    }
};

UnifiedGraphCache::UnifiedGraphCache() : impl_(std::make_unique<Impl>()) {}

UnifiedGraphCache::~UnifiedGraphCache() = default;

size_t UnifiedGraphCache::size() const noexcept {
    return impl_ ? impl_->table.size() : 0;
}

void UnifiedGraphCache::clear(GpuContext& ctx) {
    if (!impl_ || impl_->table.empty()) return;
    sync_target_streams(ctx, -1);
    impl_->table.for_each_value([&](CapturedGraphEntry& entry) {
        destroy_entry_execs(ctx, entry);
    });
    impl_->table.clear();
}

void UnifiedGraphCache::clear_lora_graphs(GpuContext& ctx) {
    if (!impl_ || impl_->table.empty()) return;
    const bool has_any_lora = impl_->table.any_match([](uint64_t pk, const UnifiedGraphKey&) noexcept {
        return unified_graph_detail::packed_key_has_lora(pk);
    });
    if (!has_any_lora) return;

    sync_target_streams(ctx, -1);
    impl_->table.erase_if(
        [](uint64_t pk, const UnifiedGraphKey&) noexcept {
            return unified_graph_detail::packed_key_has_lora(pk);
        },
        [&](CapturedGraphEntry& entry) {
            destroy_entry_execs(ctx, entry);
        });
}

void* UnifiedGraphCache::get_exec_raw(const UnifiedGraphKey& key, int rank) const noexcept {
    if (!impl_ || rank < 0 || rank >= kMaxTp) return nullptr;
    const CapturedGraphEntry* entry = impl_->table.find(key);
    return entry ? static_cast<void*>(entry->execs[rank]) : nullptr;
}

bool UnifiedGraphCache::ensure_captured(
    GpuContext& ctx,
    const UnifiedGraphKey& key,
    const std::function<void(int rank)>& record_rank_fn)
{
    if (!impl_) return false;
    if (impl_->table.find(key) != nullptr) return true;
    return impl_->capture_and_insert(ctx, key, record_rank_fn) != nullptr;
}

bool UnifiedGraphCache::launch_or_capture(
    GpuContext& ctx,
    const UnifiedGraphKey& key,
    const std::function<void(int rank)>& record_rank_fn)
{
    if (!impl_) return false;

    // Single O(1) flat lookup on the decode hot path (zero heap alloc, zero double lookup!)
    CapturedGraphEntry* entry = impl_->table.find(key);
    if (!entry) [[unlikely]] {
        entry = impl_->capture_and_insert(ctx, key, record_rank_fn);
        if (!entry) return false;
    }

    std::atomic<bool> launch_ok{true};
    auto launch_rank = [&](int rank) {
        const hipGraphExec_t exec = entry->execs[rank];
        const hipStream_t stream  = ctx.decode_stream(rank, key.track_a_cumask);
        if (!exec || hipGraphLaunch(exec, stream) != hipSuccess) [[unlikely]] {
            launch_ok.store(false, std::memory_order_relaxed);
        }
    };

    if (key.pp_stage >= 0) {
        ctx.parallel_for_stage(key.pp_stage, launch_rank);
    } else {
        ctx.parallel_for_ranks(launch_rank);
    }
    return launch_ok.load(std::memory_order_relaxed);
}

} // namespace sybila

#endif // SYBILA_UNIFIED_GRAPH_DETAIL_ONLY
