#pragma once

// ============================================================================
// sybila_core: Unified Level-1 / Level-2 Weight Sleep & Wake Manager
// Replaces 4 verbatim ~170-line copies across Dsv41, NemoChonk, Qwen4, Generic.
// Zero hot-path overhead (only invoked on admin /sleep & /wake_up).
// ============================================================================

#include "models/common/hip_mem.hpp"
#include "sybila/config.hpp"
#include "sybila/runtime.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <new>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

namespace sybila::models_common {

// Type-erased pointer slot descriptor for atomic GPU <-> Host RAM L1 sleep/wake.
struct TrackedWeightBuf {
    void* (*get)(void* slot) = nullptr;
    void  (*set)(void* slot, void* p) = nullptr;
    void*  slot  = nullptr;
    size_t bytes = 0;

    template <typename T>
    static TrackedWeightBuf make(T*& field, size_t nbytes) noexcept {
        TrackedWeightBuf rec;
        rec.get   = [](void* s) -> void* { return static_cast<void*>(*static_cast<T**>(s)); };
        rec.set   = [](void* s, void* p) { *static_cast<T**>(s) = static_cast<T*>(p); };
        rec.slot  = static_cast<void*>(&field);
        rec.bytes = nbytes;
        return rec;
    }
};

template <typename T>
inline bool alloc_tracked_weight(
    T*& dst, size_t bytes, bool zero, int rank,
    const char* model_tag, const char* buf_tag,
    std::vector<TrackedWeightBuf>* tracker) noexcept
{
    void* raw = gpu_alloc(bytes, zero, rank, model_tag, buf_tag);
    if (bytes > 0 && raw == nullptr) return false;
    dst = static_cast<T*>(raw);
    if (tracker && raw != nullptr && bytes > 0) {
        tracker->push_back(TrackedWeightBuf::make(dst, bytes));
    }
    return true;
}

template <typename T>
inline bool upload_tracked_weight(
    T*& dst, const void* host_src, size_t bytes,
    hipStream_t st, int rank,
    const char* model_tag, const char* buf_tag,
    std::vector<TrackedWeightBuf>* tracker) noexcept
{
    if (!alloc_tracked_weight(dst, bytes, false, rank, model_tag, buf_tag, tracker)) {
        return false;
    }
    if (bytes == 0 || host_src == nullptr) return true;
    return hipMemcpyAsync(dst, host_src, bytes, hipMemcpyHostToDevice, st) == hipSuccess;
}

struct NoopRankHook {
    void operator()(int) const noexcept {}
};

struct NoopAllHook {
    void operator()() const noexcept {}
};

class WeightSleepManager {
public:
    std::vector<TrackedWeightBuf> slots[kMaxTp];
    std::vector<uint8_t>          host_slab[kMaxTp];
    int                           sleep_level = 0;

    bool is_sleeping() const noexcept { return sleep_level != 0; }

    void clear_rank(int rank) noexcept {
        if (rank >= 0 && rank < kMaxTp) {
            slots[rank].clear();
            std::vector<uint8_t>().swap(host_slab[rank]);
        }
    }

    void clear_all() noexcept {
        for (int r = 0; r < kMaxTp; ++r) {
            clear_rank(r);
        }
        sleep_level = 0;
    }

    void release_host_slabs(int total_ranks) noexcept {
        for (int r = 0; r < total_ranks && r < kMaxTp; ++r) {
            std::vector<uint8_t>().swap(host_slab[r]);
        }
    }

    template <typename FreeWeightsFn, typename PreL1FreeRankFn = NoopRankHook>
    bool sleep(GpuContext& ctx,
               const char* model_tag,
               int total_ranks,
               int tp_size,
               bool weights_loaded,
               int level,
               FreeWeightsFn&& free_weights_fn,
               PreL1FreeRankFn&& pre_l1_free_rank = {})
    {
        if (level != 1 && level != 2) return false;
        if (!weights_loaded && sleep_level == 0) return false;
        if (total_ranks <= 0 || tp_size <= 0) return false;
        if (sleep_level == level) return true;
        if (sleep_level == 2 && level == 1) return false;

        const auto t0 = std::chrono::steady_clock::now();

        if (level == 2) {
            ctx.parallel_for_ranks([&](int rank) {
                (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
                (void)hipDeviceSynchronize();
            });
            free_weights_fn(ctx);
            sleep_level = 2;
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[sybila][%s] Sleep L2 complete in %.2fs (0 VRAM, 0 host backup)\n",
                         model_tag, dt);
            return true;
        }

        // Level 1: two-phase atomic GPU -> Host RAM backup + hipFree
        std::atomic<bool>   copy_ok{true};
        std::atomic<size_t> total_bytes_all{0};
        ctx.parallel_for_ranks([&](int rank) {
            (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
            (void)hipDeviceSynchronize();
            hipStream_t st = ctx.dma_streams[rank] ? ctx.dma_streams[rank] : ctx.main_streams[rank];

            size_t total_b = 0;
            for (const auto& rec : slots[rank]) {
                if (rec.get(rec.slot) != nullptr) total_b += rec.bytes;
            }
            try {
                host_slab[rank].resize(total_b);
            } catch (const std::bad_alloc&) {
                copy_ok.store(false, std::memory_order_release);
                return;
            }

            size_t off = 0;
            bool ok = true;
            for (const auto& rec : slots[rank]) {
                void* p = rec.get(rec.slot);
                if (p == nullptr || rec.bytes == 0) continue;
                if (hipMemcpyAsync(host_slab[rank].data() + off, p, rec.bytes,
                                   hipMemcpyDeviceToHost, st) != hipSuccess) {
                    ok = false;
                    break;
                }
                off += rec.bytes;
            }
            if (ok && hipStreamSynchronize(st) != hipSuccess) ok = false;
            if (!ok) {
                copy_ok.store(false, std::memory_order_release);
                return;
            }
            total_bytes_all.fetch_add(total_b, std::memory_order_relaxed);
        });

        if (!copy_ok.load()) {
            release_host_slabs(total_ranks);
            return false;
        }

        ctx.parallel_for_ranks([&](int rank) {
            (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
            pre_l1_free_rank(rank);
            for (const auto& rec : slots[rank]) {
                void* p = rec.get(rec.slot);
                if (p != nullptr) {
                    (void)hipFree(p);
                    rec.set(rec.slot, nullptr);
                }
            }
        });

        sleep_level = 1;
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[sybila][%s] Sleep L1 complete in %.2fs (%.2f GiB offloaded to host RAM)\n",
                     model_tag, dt,
                     static_cast<double>(total_bytes_all.load()) / (1024.0 * 1024.0 * 1024.0));
        return true;
    }

    template <typename LoadWeightsFn,
              typename PostL1RankFn = NoopRankHook,
              typename PostL1AllFn  = NoopAllHook,
              typename RollbackRankFn = NoopRankHook>
    bool wake(GpuContext& ctx,
              const char* model_tag,
              int total_ranks,
              SafetensorsIndex* ckpt_for_l2,
              LoadWeightsFn&& load_weights_fn,
              PostL1RankFn&& post_l1_rank = {},
              PostL1AllFn&& post_l1_all = {},
              RollbackRankFn&& rollback_rank = {})
    {
        if (sleep_level == 0) return true;
        const auto t0 = std::chrono::steady_clock::now();

        if (sleep_level == 2) {
            bool ok = false;
            if (ckpt_for_l2 != nullptr) {
                ok = load_weights_fn(ctx, *ckpt_for_l2);
            } else if (!ctx.cfg.model_dir.empty()) {
                SafetensorsIndex tmp_ckpt;
                std::string err;
                if (tmp_ckpt.open(ctx.cfg.model_dir, &err)) {
                    ok = load_weights_fn(ctx, tmp_ckpt);
                }
            }
            if (!ok) {
                sleep_level = 2;
                return false;
            }
            sleep_level = 0;
            return true;
        }

        // Level 1 wake: parallel H2D restore (atomic rollback on OOM/error!)
        std::atomic<bool>   wake_ok{true};
        std::atomic<size_t> total_bytes_all{0};
        ctx.parallel_for_ranks([&](int rank) {
            (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
            hipStream_t st = ctx.dma_streams[rank] ? ctx.dma_streams[rank] : ctx.main_streams[rank];
            const auto& slab = host_slab[rank];
            size_t off = 0;
            bool ok = true;
            for (const auto& rec : slots[rank]) {
                if (rec.bytes == 0) continue;
                if (off + rec.bytes > slab.size()) {
                    ok = false;
                    break;
                }
                void* p = gpu_alloc(rec.bytes, false, rank, model_tag, "wake");
                if (p == nullptr) {
                    ok = false;
                    break;
                }
                rec.set(rec.slot, p);
                if (hipMemcpyAsync(p, slab.data() + off, rec.bytes,
                                   hipMemcpyHostToDevice, st) != hipSuccess) {
                    ok = false;
                    break;
                }
                off += rec.bytes;
            }
            if (ok && hipStreamSynchronize(st) != hipSuccess) ok = false;
            if (!ok) {
                wake_ok.store(false, std::memory_order_release);
                return;
            }
            post_l1_rank(rank);
            total_bytes_all.fetch_add(off, std::memory_order_relaxed);
        });

        if (!wake_ok.load()) {
            ctx.parallel_for_ranks([&](int rank) {
                (void)hipSetDevice(ctx.cfg.device_ids[static_cast<size_t>(rank)]);
                rollback_rank(rank);
                for (const auto& rec : slots[rank]) {
                    void* p = rec.get(rec.slot);
                    if (p != nullptr) {
                        (void)hipFree(p);
                        rec.set(rec.slot, nullptr);
                    }
                }
            });
            return false;
        }

        post_l1_all();
        release_host_slabs(total_ranks);
        sleep_level = 0;
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[sybila][%s] Wake L1 complete in %.2fs (%.2f GiB restored to GPU)\n",
                     model_tag, dt,
                     static_cast<double>(total_bytes_all.load()) / (1024.0 * 1024.0 * 1024.0));
        return true;
    }
};

} // namespace sybila::models_common
