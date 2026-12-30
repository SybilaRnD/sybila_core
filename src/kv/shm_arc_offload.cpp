#include "sybila/kv_cache.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace sybila {

namespace {

std::atomic<uint64_t> g_shm_instance_seq{0};

inline size_t align_up_4096(size_t n) noexcept {
    return (n + 4095ULL) & ~4095ULL;
}

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
struct HipDeviceGuard {
    int  prev_dev = -1;
    bool switched = false;

    explicit HipDeviceGuard(int target_dev) {
        if (hipGetDevice(&prev_dev) == hipSuccess) {
            if (prev_dev != target_dev && hipSetDevice(target_dev) == hipSuccess) {
                switched = true;
            }
        } else {
            prev_dev = -1;
            (void)hipSetDevice(target_dev);
        }
    }
    ~HipDeviceGuard() {
        if (switched && prev_dev >= 0) (void)hipSetDevice(prev_dev);
    }
    HipDeviceGuard(const HipDeviceGuard&) = delete;
    HipDeviceGuard& operator=(const HipDeviceGuard&) = delete;
};
#endif

struct BounceBuffer {
    uint8_t* ptr          = nullptr;
    size_t   capacity     = 0;
    size_t   write_offset = 0;
    int32_t  in_flight    = 0;
    bool     sealed       = false;
    bool     is_temp      = false;
};

struct PendingBlockJob {
    uint64_t      block_hash    = 0;
    Digest256     mm_tag        = kZeroDigest256;
    uint64_t      d2h_ticket    = 0;
    BounceBuffer* bounce_buf    = nullptr;
    size_t        bounce_offset = 0;
    size_t        payload_bytes = 0;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    hipEvent_t    wait_event    = nullptr;
    hipEvent_t    dma_event     = nullptr;
#endif
};

struct ArcResidentEntry {
    int64_t                       slot  = -1;
    bool                          in_t2 = false;
    Digest256                     mm_tag = kZeroDigest256;
    std::list<uint64_t>::iterator it;
};

} // namespace

struct ShmArcOffload::Impl {
    // Backing memory (/dev/shm MAP_SHARED on Linux, heap fallback on non-Linux CPU tests)
    uint8_t* shm_base     = nullptr;
    bool     is_mmap      = false;
    size_t   mapped_bytes = 0;
    size_t   slot_stride  = 0;
    uint64_t capacity     = 0;
    int      gpu0_dev_id  = 0;

    // True ARC (T1, T2, B1, B2 + adaptive split p)
    mutable std::mutex                                              arc_mtx;
    size_t                                                          p = 0;
    std::list<uint64_t>                                             t1;
    std::list<uint64_t>                                             t2;
    std::list<uint64_t>                                             b1;
    std::list<uint64_t>                                             b2;
    std::unordered_map<uint64_t, ArcResidentEntry>                  resident;
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator>     b1_map;
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator>     b2_map;
    std::unordered_map<uint64_t, uint64_t>                          inflight_stores;
    std::vector<int32_t>                                            slot_pins;
    std::vector<int64_t>                                            free_slots;

    // Pinned bounce + async scatter state (disabled when cpu_only == true)
    bool       cpu_only = true;
    std::mutex dma_mtx;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    hipStream_t dma_stream     = nullptr;
    hipEvent_t  last_d2h_event = nullptr;
#endif

    // Monotonic GPU-0 D2H ticket tracking for multi-stream WAR guard!
    std::atomic<uint64_t> next_d2h_ticket{1};
    std::atomic<uint64_t> latest_enqueued_ticket{0};
    std::atomic<uint64_t> completed_d2h_ticket{0};
    std::atomic<uint64_t> war_waits{0};
    std::atomic<bool>     test_hold_d2h_completion{false};

    // Bounce pool + background scatter thread
    std::vector<std::unique_ptr<BounceBuffer>> bounce_pool;
    size_t                                     active_bounce_idx = 0;
    std::mutex                                 queue_mtx;
    std::condition_variable                    queue_cv;
    std::deque<PendingBlockJob>                scatter_queue;
    bool                                       stop_worker = false;
    std::thread                                scatter_thread;

    void advance_completed_ticket(uint64_t ticket) noexcept {
        uint64_t cur = completed_d2h_ticket.load(std::memory_order_acquire);
        while (ticket > cur &&
               !completed_d2h_ticket.compare_exchange_weak(
                   cur, ticket, std::memory_order_release, std::memory_order_acquire)) {
        }
    }

    // Must hold arc_mtx!
    void trim_ghosts_locked() {
        const size_t cap = static_cast<size_t>(capacity);
        while (b1.size() > cap) {
            uint64_t k = b1.back();
            b1.pop_back();
            b1_map.erase(k);
        }
        while (b2.size() > cap) {
            uint64_t k = b2.back();
            b2.pop_back();
            b2_map.erase(k);
        }
    }

    // Must hold arc_mtx! Evicts 1 unpinned entry per ARC replacement policy -> returns freed slot or -1
    int64_t replace_locked(bool in_b2) {
        auto try_evict_from = [&](std::list<uint64_t>& lst, bool from_t1) -> int64_t {
            for (auto rit = lst.rbegin(); rit != lst.rend(); ++rit) {
                const uint64_t k = *rit;
                auto it = resident.find(k);
                if (it == resident.end()) continue;
                const int64_t slot = it->second.slot;
                if (slot >= 0 && slot_pins[static_cast<size_t>(slot)] > 0) continue;

                lst.erase(it->second.it);
                resident.erase(it);
                if (from_t1) {
                    b1.push_front(k);
                    b1_map[k] = b1.begin();
                } else {
                    b2.push_front(k);
                    b2_map[k] = b2.begin();
                }
                trim_ghosts_locked();
                return slot;
            }
            return -1;
        };

        const bool prefer_t1 =
            !t1.empty() && ((t1.size() > p) || (in_b2 && t1.size() == p));
        int64_t slot = prefer_t1 ? try_evict_from(t1, true) : try_evict_from(t2, false);
        if (slot < 0) {
            slot = prefer_t1 ? try_evict_from(t2, false) : try_evict_from(t1, true);
        }
        return slot;
    }

    // Must hold arc_mtx! Reserves & pins a CPU slot for `block_hash`, returns slot >= 0 or -1.
    int64_t reserve_slot_locked(uint64_t block_hash, bool& out_target_t2) {
        out_target_t2 = false;
        auto rit = resident.find(block_hash);
        if (rit != resident.end()) {
            // Already resident: skip duplicate store
            return -1;
        }
        bool in_b1 = false;
        bool in_b2 = false;
        if (auto it1 = b1_map.find(block_hash); it1 != b1_map.end()) {
            in_b1 = true;
            const size_t delta = (b1.size() >= b2.size()) ? 1 : (b2.size() / std::max<size_t>(1, b1.size()));
            p = std::min<size_t>(static_cast<size_t>(capacity), p + delta);
            b1.erase(it1->second);
            b1_map.erase(it1);
            out_target_t2 = true;
        } else if (auto it2 = b2_map.find(block_hash); it2 != b2_map.end()) {
            in_b2 = true;
            const size_t delta = (b2.size() >= b1.size()) ? 1 : (b1.size() / std::max<size_t>(1, b2.size()));
            p = (p > delta) ? (p - delta) : 0;
            b2.erase(it2->second);
            b2_map.erase(it2);
            out_target_t2 = true;
        }
        (void)in_b1;

        int64_t slot = -1;
        if (!free_slots.empty()) {
            slot = free_slots.back();
            free_slots.pop_back();
        } else {
            slot = replace_locked(in_b2);
        }
        if (slot >= 0) {
            slot_pins[static_cast<size_t>(slot)] += 1;
        }
        return slot;
    }

    // Must hold arc_mtx! Commits completed write into T1 or T2 and unpins slot.
    void commit_slot_locked(uint64_t block_hash, int64_t slot, bool to_t2, const Digest256& mm_tag) {
        if (slot < 0) return;
        if (resident.find(block_hash) != resident.end()) {
            slot_pins[static_cast<size_t>(slot)] -= 1;
            free_slots.push_back(slot);
            return;
        }
        auto& lst = to_t2 ? t2 : t1;
        lst.push_front(block_hash);
        resident.emplace(block_hash, ArcResidentEntry{slot, to_t2, mm_tag, lst.begin()});
        slot_pins[static_cast<size_t>(slot)] -= 1;
    }

    void scatter_worker_loop() {
        while (true) {
            PendingBlockJob job;
            {
                std::unique_lock<std::mutex> lk(queue_mtx);
                queue_cv.wait(lk, [&]() { return stop_worker || !scatter_queue.empty(); });
                if (stop_worker && scatter_queue.empty()) return;
                job = scatter_queue.front();
                scatter_queue.pop_front();
            }

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
            if (job.dma_event != nullptr || job.wait_event != nullptr) {
                HipDeviceGuard dev0(gpu0_dev_id);
                if (job.dma_event != nullptr) {
                    (void)hipEventSynchronize(job.dma_event);
                    (void)hipEventDestroy(job.dma_event);
                }
                if (job.wait_event != nullptr) {
                    (void)hipEventDestroy(job.wait_event);
                }
            }
#endif
            if (!test_hold_d2h_completion.load(std::memory_order_acquire)) {
                advance_completed_ticket(job.d2h_ticket);
            }

            // Copy from pinned bounce buffer into /dev/shm slot
            int64_t slot = -1;
            bool to_t2 = false;
            {
                std::lock_guard<std::mutex> lk(arc_mtx);
                slot = reserve_slot_locked(job.block_hash, to_t2);
            }
            if (slot >= 0 && job.bounce_buf != nullptr && job.bounce_buf->ptr != nullptr) {
                uint8_t* dst = shm_base + static_cast<size_t>(slot) * slot_stride;
                std::memcpy(dst, job.bounce_buf->ptr + job.bounce_offset, job.payload_bytes);
                std::lock_guard<std::mutex> lk(arc_mtx);
                commit_slot_locked(job.block_hash, slot, to_t2, job.mm_tag);
                inflight_stores.erase(job.block_hash);
            } else {
                std::lock_guard<std::mutex> lk(arc_mtx);
                if (slot >= 0) {
                    if (slot_pins[static_cast<size_t>(slot)] > 0) slot_pins[static_cast<size_t>(slot)] -= 1;
                    free_slots.push_back(slot);
                }
                inflight_stores.erase(job.block_hash);
            }

            // Release bounce buffer ref
            if (job.bounce_buf != nullptr) {
                std::lock_guard<std::mutex> dlk(dma_mtx);
                job.bounce_buf->in_flight -= 1;
                if (job.bounce_buf->in_flight <= 0) {
                    if (job.bounce_buf->is_temp) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
                        HipDeviceGuard dev0(gpu0_dev_id);
                        if (job.bounce_buf->ptr) (void)hipHostFree(job.bounce_buf->ptr);
#else
                        std::free(job.bounce_buf->ptr);
#endif
                        delete job.bounce_buf;
                    } else {
                        job.bounce_buf->write_offset = 0;
                        job.bounce_buf->sealed = false;
                    }
                }
            }
        }
    }

    ~Impl() {
        if (scatter_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(queue_mtx);
                stop_worker = true;
            }
            queue_cv.notify_all();
            scatter_thread.join();
        }
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
        if (!cpu_only) {
            HipDeviceGuard dev0(gpu0_dev_id);
            if (last_d2h_event) {
                (void)hipEventDestroy(last_d2h_event);
                last_d2h_event = nullptr;
            }
            if (dma_stream) {
                (void)hipStreamSynchronize(dma_stream);
                (void)hipStreamDestroy(dma_stream);
                dma_stream = nullptr;
            }
            for (auto& bb : bounce_pool) {
                if (bb && bb->ptr) {
                    (void)hipHostFree(bb->ptr);
                    bb->ptr = nullptr;
                }
            }
        }
#endif
        if (shm_base) {
#ifdef __linux__
            if (is_mmap) {
                ::munmap(shm_base, mapped_bytes);
            } else {
                std::free(shm_base);
            }
#else
            std::free(shm_base);
#endif
            shm_base = nullptr;
        }
    }
};

ShmArcOffload::ShmArcOffload() = default;

ShmArcOffload::~ShmArcOffload() {
    shutdown();
}

bool ShmArcOffload::init(uint64_t cpu_bytes,
                         size_t block_payload_bytes,
                         int bounce_mb,
                         int num_bounce_bufs,
                         int gpu0_device_id) {
    shutdown();
    if (cpu_bytes == 0 || block_payload_bytes == 0) {
        return true; // disabled cleanly
    }
    if (block_payload_bytes > std::numeric_limits<size_t>::max() - 4095ULL) return false;

    const size_t stride = align_up_4096(block_payload_bytes);
    if (stride == 0) return false;
    const uint64_t cap = cpu_bytes / static_cast<uint64_t>(stride);
    if (cap == 0) return false;

    auto impl = std::make_unique<Impl>();
    impl->slot_stride  = stride;
    impl->capacity     = cap;
    impl->mapped_bytes = static_cast<size_t>(cap) * stride;
    impl->gpu0_dev_id  = gpu0_device_id;

#ifdef __linux__
    const uint64_t seq = g_shm_instance_seq.fetch_add(1, std::memory_order_relaxed);
    std::string shm_name = "/sybila_arc_" + std::to_string(::getpid()) + "_" + std::to_string(seq);
    int fd = ::shm_open(shm_name.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd >= 0) {
        // Unlink immediately so /dev/shm file is always reclaimed even on crash
        (void)::shm_unlink(shm_name.c_str());
        if (::ftruncate(fd, static_cast<off_t>(impl->mapped_bytes)) == 0) {
            void* p = ::mmap(nullptr, impl->mapped_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            ::close(fd);
            if (p != MAP_FAILED) {
                impl->shm_base = static_cast<uint8_t*>(p);
                impl->is_mmap  = true;
            }
        } else {
            ::close(fd);
        }
    }
#endif
    if (impl->shm_base == nullptr) {
        impl->shm_base = static_cast<uint8_t*>(std::calloc(1, impl->mapped_bytes));
        impl->is_mmap  = false;
        if (impl->shm_base == nullptr) return false;
    }

    impl->slot_pins.assign(static_cast<size_t>(cap), 0);
    impl->free_slots.reserve(static_cast<size_t>(cap));
    for (int64_t i = static_cast<int64_t>(cap) - 1; i >= 0; --i) {
        impl->free_slots.push_back(i);
    }

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    if (bounce_mb > 0) {
        impl->cpu_only = false;
        HipDeviceGuard dev0(gpu0_device_id);
        if (hipStreamCreateWithFlags(&impl->dma_stream, hipStreamNonBlocking) != hipSuccess) {
            return false;
        }
        const int nbufs = std::max(2, num_bounce_bufs);
        const size_t bcap = std::max<size_t>(static_cast<size_t>(bounce_mb) * 1024ULL * 1024ULL, stride);
        impl->bounce_pool.reserve(static_cast<size_t>(nbufs));
        for (int i = 0; i < nbufs; ++i) {
            auto bb = std::make_unique<BounceBuffer>();
            bb->capacity = bcap;
            if (hipHostMalloc(reinterpret_cast<void**>(&bb->ptr), bcap, hipHostMallocDefault) != hipSuccess) {
                return false;
            }
            impl->bounce_pool.push_back(std::move(bb));
        }
        impl->scatter_thread = std::thread(&Impl::scatter_worker_loop, impl.get());
    } else {
        impl->cpu_only = true;
    }
#else
    (void)bounce_mb;
    (void)num_bounce_bufs;
    impl->cpu_only = true;
#endif

    impl_             = std::move(impl);
    total_cpu_blocks_ = cap;
    block_bytes_      = block_payload_bytes;
    hits_.store(0ULL, std::memory_order_relaxed);
    enabled_          = true;
    return true;
}

void ShmArcOffload::shutdown() {
    impl_.reset();
    enabled_          = false;
    total_cpu_blocks_ = 0;
    block_bytes_      = 0;
}

int64_t ShmArcOffload::lookup_and_pin(uint64_t block_hash, const Digest256* expected_mm_tag) {
    if (!enabled_ || !impl_) return -1;
    std::lock_guard<std::mutex> lk(impl_->arc_mtx);
    auto it = impl_->resident.find(block_hash);
    if (it == impl_->resident.end()) return -1;

    const Digest256 want = (expected_mm_tag != nullptr) ? *expected_mm_tag : kZeroDigest256;
    if (it->second.mm_tag != want) return -1;

    // Promote hit to MRU of T2!
    auto& entry = it->second;
    if (entry.in_t2) {
        impl_->t2.erase(entry.it);
    } else {
        impl_->t1.erase(entry.it);
        entry.in_t2 = true;
    }
    impl_->t2.push_front(block_hash);
    entry.it = impl_->t2.begin();

    impl_->slot_pins[static_cast<size_t>(entry.slot)] += 1;
    hits_.fetch_add(1ULL, std::memory_order_relaxed);
    return entry.slot;
}

void ShmArcOffload::unpin(int64_t cpu_block_id) {
    if (!enabled_ || !impl_) return;
    if (cpu_block_id < 0 || static_cast<uint64_t>(cpu_block_id) >= total_cpu_blocks_) return;
    std::lock_guard<std::mutex> lk(impl_->arc_mtx);
    auto& p = impl_->slot_pins[static_cast<size_t>(cpu_block_id)];
    if (p > 0) --p;
}

bool ShmArcOffload::contains(uint64_t block_hash, const Digest256* expected_mm_tag) const {
    if (!enabled_ || !impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->arc_mtx);
    auto it = impl_->resident.find(block_hash);
    if (it == impl_->resident.end()) return false;
    const Digest256 want = (expected_mm_tag != nullptr) ? *expected_mm_tag : kZeroDigest256;
    return it->second.mm_tag == want;
}

bool ShmArcOffload::enqueue_store_from_gpu0(uint64_t block_hash,
                                            const std::vector<const void*>& gpu0_ptrs,
                                            const std::vector<size_t>& sizes,
                                            hipStream_t compute_stream,
                                            uint64_t* out_ticket,
                                            const Digest256* mm_tag) {
    if (out_ticket) *out_ticket = 0;
    if (!enabled_ || !impl_ || gpu0_ptrs.size() != sizes.size() || gpu0_ptrs.empty()) {
        return false;
    }

    size_t total_bytes = 0;
    for (size_t i = 0; i < sizes.size(); ++i) {
        const size_t sz = sizes[i];
        if (sz > 0 && gpu0_ptrs[i] == nullptr) return false;
        if (sz > block_bytes_ - total_bytes) return false;
        total_bytes += sz;
    }
    if (total_bytes == 0) return false;

    const Digest256 tag = (mm_tag != nullptr) ? *mm_tag : kZeroDigest256;

    {
        std::lock_guard<std::mutex> lk(impl_->arc_mtx);
        if (impl_->resident.find(block_hash) != impl_->resident.end()) {
            return true; // already cached
        }
        if (impl_->inflight_stores.find(block_hash) != impl_->inflight_stores.end()) {
            if (out_ticket) *out_ticket = impl_->inflight_stores[block_hash];
            return true;
        }
    }

    const uint64_t ticket = impl_->next_d2h_ticket.fetch_add(1, std::memory_order_relaxed);
    impl_->latest_enqueued_ticket.store(ticket, std::memory_order_release);
    if (out_ticket) *out_ticket = ticket;

    // CPU-only mode: direct synchronous host memcpy into /dev/shm slot!
    if (impl_->cpu_only) {
        int64_t slot = -1;
        bool to_t2 = false;
        {
            std::lock_guard<std::mutex> lk(impl_->arc_mtx);
            slot = impl_->reserve_slot_locked(block_hash, to_t2);
        }
        if (slot < 0) return false;
        uint8_t* dst = impl_->shm_base + static_cast<size_t>(slot) * impl_->slot_stride;
        size_t off = 0;
        for (size_t i = 0; i < gpu0_ptrs.size(); ++i) {
            if (sizes[i] == 0) continue;
            if (!gpu0_ptrs[i]) {
                std::lock_guard<std::mutex> lk(impl_->arc_mtx);
                impl_->slot_pins[static_cast<size_t>(slot)] -= 1;
                impl_->free_slots.push_back(slot);
                return false;
            }
            std::memcpy(dst + off, gpu0_ptrs[i], sizes[i]);
            off += sizes[i];
        }
        {
            std::lock_guard<std::mutex> lk(impl_->arc_mtx);
            impl_->commit_slot_locked(block_hash, slot, to_t2, tag);
        }
        if (!impl_->test_hold_d2h_completion.load(std::memory_order_acquire)) {
            impl_->advance_completed_ticket(ticket);
        }
        return true;
    }

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    {
        std::lock_guard<std::mutex> lk(impl_->arc_mtx);
        impl_->inflight_stores[block_hash] = ticket;
    }

    std::lock_guard<std::mutex> dlk(impl_->dma_mtx);
    HipDeviceGuard dev0(impl_->gpu0_dev_id);

    // Pick a bounce buffer with enough space (or allocate a temporary one if all busy)
    BounceBuffer* bb = nullptr;
    size_t boff = 0;
    for (size_t attempt = 0; attempt < impl_->bounce_pool.size(); ++attempt) {
        size_t idx = (impl_->active_bounce_idx + attempt) % impl_->bounce_pool.size();
        auto* cand = impl_->bounce_pool[idx].get();
        if (!cand->sealed && cand->write_offset + total_bytes <= cand->capacity) {
            bb = cand;
            boff = cand->write_offset;
            cand->write_offset += total_bytes;
            cand->in_flight += 1;
            impl_->active_bounce_idx = idx;
            break;
        }
    }
    if (!bb) {
        bb = new BounceBuffer();
        bb->capacity  = total_bytes;
        bb->in_flight = 1;
        bb->is_temp   = true;
        if (hipHostMalloc(reinterpret_cast<void**>(&bb->ptr), total_bytes, hipHostMallocDefault) != hipSuccess) {
            delete bb;
            std::lock_guard<std::mutex> lk(impl_->arc_mtx);
            impl_->inflight_stores.erase(block_hash);
            return false;
        }
        boff = 0;
    }

    hipEvent_t wait_ev = nullptr;
    hipEvent_t dma_ev  = nullptr;
    (void)hipEventCreateWithFlags(&dma_ev, hipEventDisableTiming);
    if (compute_stream != nullptr) {
        (void)hipEventCreateWithFlags(&wait_ev, hipEventDisableTiming);
        (void)hipEventRecord(wait_ev, compute_stream);
        (void)hipStreamWaitEvent(impl_->dma_stream, wait_ev, 0);
    }

    size_t off = 0;
    for (size_t i = 0; i < gpu0_ptrs.size(); ++i) {
        if (sizes[i] == 0) continue;
        (void)hipMemcpyAsync(bb->ptr + boff + off, gpu0_ptrs[i], sizes[i],
                             hipMemcpyDeviceToHost, impl_->dma_stream);
        off += sizes[i];
    }
    (void)hipEventRecord(dma_ev, impl_->dma_stream);

    if (impl_->last_d2h_event == nullptr) {
        (void)hipEventCreateWithFlags(&impl_->last_d2h_event, hipEventDisableTiming);
    }
    (void)hipEventRecord(impl_->last_d2h_event, impl_->dma_stream);

    {
        std::lock_guard<std::mutex> qlk(impl_->queue_mtx);
        impl_->scatter_queue.push_back(PendingBlockJob{
            block_hash, tag, ticket, bb, boff, total_bytes, wait_ev, dma_ev
        });
    }
    impl_->queue_cv.notify_one();
    return true;
#else
    (void)compute_stream;
    return false;
#endif
}

void ShmArcOffload::wait_d2h_before_reuse(uint64_t ticket,
                                          const hipStream_t* writer_streams,
                                          int num_streams) {
    if (!enabled_ || !impl_ || ticket == 0) return;
    if (impl_->completed_d2h_ticket.load(std::memory_order_acquire) >= ticket) {
        return; // Fast lock-free path: D2H already completed!
    }

    impl_->war_waits.fetch_add(1, std::memory_order_relaxed);
    if (impl_->cpu_only) {
        impl_->advance_completed_ticket(ticket);
        return;
    }

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    std::lock_guard<std::mutex> dlk(impl_->dma_mtx);
    if (impl_->completed_d2h_ticket.load(std::memory_order_acquire) >= ticket) {
        return;
    }
    HipDeviceGuard dev0(impl_->gpu0_dev_id);

    // Inject non-blocking GPU stream wait onto EVERY active decode stream (fixes Audit D8!)
    bool injected_any = false;
    if (writer_streams != nullptr && num_streams > 0 && impl_->last_d2h_event != nullptr) {
        for (int i = 0; i < num_streams; ++i) {
            hipStream_t s = writer_streams[i];
            if (s == nullptr) continue;
            bool dup = false;
            for (int j = 0; j < i; ++j) {
                if (writer_streams[j] == s) { dup = true; break; }
            }
            if (dup) continue;
            (void)hipStreamWaitEvent(s, impl_->last_d2h_event, 0);
            injected_any = true;
        }
    }
    if (!injected_any && impl_->dma_stream != nullptr) {
        (void)hipStreamSynchronize(impl_->dma_stream);
        const uint64_t latest = impl_->latest_enqueued_ticket.load(std::memory_order_acquire);
        impl_->advance_completed_ticket(std::max(ticket, latest));
    }
#else
    (void)writer_streams;
    (void)num_streams;
#endif
}

uint64_t ShmArcOffload::completed_d2h_ticket() const noexcept {
    if (!enabled_ || !impl_) return 0;
    return impl_->completed_d2h_ticket.load(std::memory_order_acquire);
}

uint64_t ShmArcOffload::latest_enqueued_d2h_ticket() const noexcept {
    if (!enabled_ || !impl_) return 0;
    return impl_->latest_enqueued_ticket.load(std::memory_order_acquire);
}

uint64_t ShmArcOffload::war_wait_count() const noexcept {
    if (!enabled_ || !impl_) return 0;
    return impl_->war_waits.load(std::memory_order_relaxed);
}

void ShmArcOffload::set_test_hold_d2h_completion(bool hold) {
    if (!impl_) return;
    impl_->test_hold_d2h_completion.store(hold, std::memory_order_release);
    if (!hold) {
        impl_->advance_completed_ticket(impl_->latest_enqueued_ticket.load(std::memory_order_acquire));
    }
}

bool ShmArcOffload::load_block_to_gpu(int device_id,
                                      int64_t cpu_block_id,
                                      const std::vector<void*>& dst_ptrs,
                                      const std::vector<size_t>& sizes,
                                      hipStream_t stream) {
    if (!enabled_ || !impl_) return false;
    if (cpu_block_id < 0 || static_cast<uint64_t>(cpu_block_id) >= total_cpu_blocks_) return false;
    if (dst_ptrs.size() != sizes.size() || dst_ptrs.empty()) return false;

    size_t total_bytes = 0;
    for (size_t i = 0; i < sizes.size(); ++i) {
        const size_t sz = sizes[i];
        if (sz > 0 && dst_ptrs[i] == nullptr) return false;
        if (sz > block_bytes_ - total_bytes) return false;
        total_bytes += sz;
    }
    if (total_bytes == 0) return false;

    const uint8_t* src_base = impl_->shm_base + static_cast<size_t>(cpu_block_id) * impl_->slot_stride;

    if (impl_->cpu_only) {
        size_t off = 0;
        for (size_t i = 0; i < dst_ptrs.size(); ++i) {
            if (sizes[i] == 0) continue;
            if (!dst_ptrs[i]) return false;
            std::memcpy(dst_ptrs[i], src_base + off, sizes[i]);
            off += sizes[i];
        }
        return true;
    }

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    HipDeviceGuard dev(device_id);
    size_t off = 0;
    for (size_t i = 0; i < dst_ptrs.size(); ++i) {
        if (sizes[i] == 0) continue;
        if (!dst_ptrs[i]) return false;
        hipError_t err = hipMemcpyAsync(dst_ptrs[i], src_base + off, sizes[i],
                                        hipMemcpyHostToDevice, stream);
        if (err != hipSuccess) return false;
        off += sizes[i];
    }
    return true;
#else
    (void)device_id;
    (void)stream;
    return false;
#endif
}

uint64_t ShmArcOffload::blocks_used() const {
    if (!enabled_ || !impl_) return 0;
    std::lock_guard<std::mutex> lk(impl_->arc_mtx);
    return static_cast<uint64_t>(impl_->resident.size());
}

} // namespace sybila
