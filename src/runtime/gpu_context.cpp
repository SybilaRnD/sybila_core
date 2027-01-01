#include "sybila/runtime.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace sybila {

namespace {

inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

inline size_t align_up(size_t n, size_t a) noexcept {
    return (n + a - 1) & ~(a - 1);
}

// ============================================================================
// Dynamic librocblas.so.5 Function Table (zero rocBLAS header dependency!)
// ============================================================================

struct RocBlasApi {
    static constexpr int kOpNone       = 111; // rocblas_operation_none
    static constexpr int kOpTranspose  = 112; // rocblas_operation_transpose
    static constexpr int kTypeF32R     = 151; // rocblas_datatype_f32_r
    static constexpr int kTypeBf16R    = 168; // rocblas_datatype_bf16_r
    static constexpr int kAlgoStandard = 0;   // rocblas_gemm_algo_standard

    using fn_init_t    = void (*)();
    using fn_create_t  = int (*)(void**);
    using fn_destroy_t = int (*)(void*);
    using fn_set_st_t  = int (*)(void*, hipStream_t);
    using fn_gemm_ex_t = int (*)(
        void*, int, int, int, int, int,
        const void*,
        const void*, int, int,
        const void*, int, int,
        const void*,
        const void*, int, int,
        void*, int, int,
        int, int, int32_t, uint32_t);

    void*          lib_handle     = nullptr;
    fn_init_t      initialize     = nullptr;
    fn_create_t    create_handle  = nullptr;
    fn_destroy_t   destroy_handle = nullptr;
    fn_set_st_t    set_stream     = nullptr;
    fn_gemm_ex_t   gemm_ex        = nullptr;
    bool           loaded         = false;
    std::once_flag once;

    bool ensure_loaded() {
        std::call_once(once, [&]() {
#ifdef __linux__
            static constexpr const char* kCandidates[] = {
                "/opt/rocm/lib/librocblas.so.5",
                "librocblas.so.5",
                "/opt/rocm/lib/librocblas.so",
                "librocblas.so"
            };
            for (const char* path : kCandidates) {
                lib_handle = ::dlopen(path, RTLD_LAZY | RTLD_LOCAL);
                if (lib_handle) break;
            }
            if (!lib_handle) {
                std::fprintf(stderr, "[sybila] ERROR: dlopen(librocblas.so.5) failed: %s\n",
                             ::dlerror());
                return;
            }
            initialize     = reinterpret_cast<fn_init_t>(::dlsym(lib_handle, "rocblas_initialize"));
            create_handle  = reinterpret_cast<fn_create_t>(::dlsym(lib_handle, "rocblas_create_handle"));
            destroy_handle = reinterpret_cast<fn_destroy_t>(::dlsym(lib_handle, "rocblas_destroy_handle"));
            set_stream     = reinterpret_cast<fn_set_st_t>(::dlsym(lib_handle, "rocblas_set_stream"));
            gemm_ex        = reinterpret_cast<fn_gemm_ex_t>(::dlsym(lib_handle, "rocblas_gemm_ex"));
            if (!create_handle || !destroy_handle || !set_stream || !gemm_ex) {
                std::fprintf(stderr, "[sybila] ERROR: Failed resolving rocBLAS symbols\n");
                return;
            }
            loaded = true;
#endif
        });
        return loaded;
    }
};

RocBlasApi g_rocblas_api;

// ============================================================================
// NUMA CPU Pinning (reads /sys/devices/system/node/nodeX/cpulist)
// ============================================================================

void pin_thread_to_numa(int numa_node, int dev_id) {
#ifdef __linux__
    std::string path = "/sys/devices/system/node/node" + std::to_string(numa_node) + "/cpulist";
    std::ifstream ifs(path);
    if (!ifs) return;
    std::string line;
    std::getline(ifs, line);
    if (line.empty()) return;

    std::vector<int> cpus;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        size_t dash = tok.find('-');
        if (dash == std::string::npos) {
            int c = std::atoi(tok.c_str());
            if (c >= 0) cpus.push_back(c);
        } else {
            int a = std::atoi(tok.substr(0, dash).c_str());
            int b = std::atoi(tok.substr(dash + 1).c_str());
            for (int c = a; c <= b; ++c) {
                if (c >= 0) cpus.push_back(c);
            }
        }
    }
    if (cpus.empty()) return;

    cpu_set_t set;
    CPU_ZERO(&set);
    // Spread sibling GCDs on the same NUMA node across distinct physical halves
    const size_t half = std::max<size_t>(1, cpus.size() / 2);
    const size_t start = (dev_id & 1) ? std::min(half, cpus.size() - 1) : 0;
    const size_t end   = (dev_id & 1) ? cpus.size() : half;
    for (size_t i = start; i < end; ++i) {
        if (cpus[i] < CPU_SETSIZE) CPU_SET(cpus[i], &set);
    }
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void)numa_node;
    (void)dev_id;
#endif
}

// ============================================================================
// HIP Allocation Helpers (Finegrained / Uncached with safe fallback)
// ============================================================================

hipError_t alloc_finegrained(void** ptr, size_t bytes) {
    *ptr = nullptr;
    if (bytes == 0) return hipSuccess;
    hipError_t e = hipExtMallocWithFlags(ptr, bytes, hipDeviceMallocFinegrained);
    if (e != hipSuccess) e = hipMalloc(ptr, bytes);
    return e;
}

hipError_t alloc_uncached(void** ptr, size_t bytes) {
    *ptr = nullptr;
    if (bytes == 0) return hipSuccess;
    hipError_t e = hipExtMallocWithFlags(ptr, bytes, hipDeviceMallocUncached);
    if (e != hipSuccess) e = alloc_finegrained(ptr, bytes);
    return e;
}

// Optional Track-A-v2 CU-masked stream creation (disjoint CUs on gfx90a!)
bool create_cumask_stream(hipStream_t* out, int cu_start, int cu_count, int total_cus) {
    *out = nullptr;
    if (cu_count <= 0 || cu_start < 0 || cu_start >= total_cus) {
        return hipStreamCreateWithFlags(out, hipStreamNonBlocking) == hipSuccess;
    }
    const int nwords = (total_cus + 31) / 32;
    std::vector<uint32_t> mask(static_cast<size_t>(nwords), 0u);
    const int cu_end = std::min(total_cus, cu_start + cu_count);
    for (int cu = cu_start; cu < cu_end; ++cu) {
        mask[static_cast<size_t>(cu >> 5)] |= (1u << (cu & 31));
    }
    hipError_t e = hipExtStreamCreateWithCUMask(out, static_cast<uint32_t>(nwords), mask.data());
    if (e != hipSuccess) {
        return hipStreamCreateWithFlags(out, hipStreamNonBlocking) == hipSuccess;
    }
    return true;
}

// Auto Direct-Link xGMI Tree + Butterfly peer discovery using P2P hop/perf rank
void compute_xgmi_peers(int tp_size,
                        int rank,
                        const std::array<int, kMaxTp>& dev_ids,
                        int32_t& peer1,
                        int32_t& peer2,
                        int32_t& peer3,
                        int32_t& topo_mode) {
    topo_mode = 0; // auto Direct-Link Tree/Butterfly
    if (tp_size <= 1) {
        peer1 = 0; peer2 = 0; peer3 = 0;
        return;
    }
    if (tp_size == 2) {
        peer1 = rank ^ 1; peer2 = rank; peer3 = rank;
        return;
    }
    if (tp_size == 4) {
        // Strict hypercube involution:
        //   peer1 = rank ^ 1 (intra-card 200 GB/s pair: {0,1}, {2,3})
        //   peer2 = rank ^ 2 (cross-card pair: {0,2}, {1,3}; Direct-Link Tree4 routes via 1-hop hubs!)
        // NOTE: Do NOT use hipDevP2PAttrPerformanceRank here — on ROCm 10.1 MI250 it returns a
        // uniform tie (4) across all pairs, which broke tie-breaking into a non-involution deadlock!
        (void)dev_ids;
        peer1 = rank ^ 1;
        peer2 = rank ^ 2;
        peer3 = rank;
        return;
    }

    // TP=8 on 4x MI250: exact 1-hop twisted 3D-cube direct-link topology!
    static constexpr int kPeer1[8] = {1, 0, 3, 2, 5, 4, 7, 6}; // intra-card 200 GB/s
    static constexpr int kPeer2[8] = {2, 3, 0, 1, 6, 7, 4, 5}; // cross-card 100 GB/s
    static constexpr int kPeer3[8] = {6, 5, 4, 7, 2, 1, 0, 3}; // twisted cube cut 100 GB/s
    peer1 = kPeer1[rank];
    peer2 = kPeer2[rank];
    peer3 = kPeer3[rank];
}

void free_rank_xgmi(XgmiRankBuffers& x) {
    if (x.b0)      { (void)hipFree(x.b0);      x.b0 = nullptr; }
    if (x.b1)      { (void)hipFree(x.b1);      x.b1 = nullptr; }
    if (x.b2)      { (void)hipFree(x.b2);      x.b2 = nullptr; }
    if (x.flags)   { (void)hipFree(x.flags);   x.flags = nullptr; }
    if (x.seq_cnt) { (void)hipFree(x.seq_cnt); x.seq_cnt = nullptr; }
}

void free_rank_arena(CommonScratchArena& a, bool is_root) {
    if (a.base)             { (void)hipFree(a.base);             a.base = nullptr; }
    if (a.local_logits_f32) { (void)hipFree(a.local_logits_f32); a.local_logits_f32 = nullptr; }
    if (a.pp_act_in)        { (void)hipFree(a.pp_act_in);        a.pp_act_in = nullptr; }
    if (a.pp_act_out)       { (void)hipFree(a.pp_act_out);       a.pp_act_out = nullptr; }
    if (is_root) {
        if (a.pinned_ring_toks)      { (void)hipHostFree(a.pinned_ring_toks); a.pinned_ring_toks = nullptr; }
        if (a.pinned_ring_nacc)      { (void)hipHostFree(a.pinned_ring_nacc); a.pinned_ring_nacc = nullptr; }
        if (a.pinned_ring_seq)       { (void)hipHostFree(a.pinned_ring_seq);  a.pinned_ring_seq = nullptr; }
        if (a.device_stop_flag)      { (void)hipHostFree(a.device_stop_flag); a.device_stop_flag = nullptr; }
        if (a.pinned_eos_ids)        { (void)hipHostFree(a.pinned_eos_ids);   a.pinned_eos_ids = nullptr; }
        if (a.pinned_mb_drafts)      { (void)hipHostFree(a.pinned_mb_drafts); a.pinned_mb_drafts = nullptr; }
        if (a.sampling_emitted_ids)  { (void)hipFree(a.sampling_emitted_ids);  a.sampling_emitted_ids = nullptr; }
        if (a.sampling_num_accepted) { (void)hipFree(a.sampling_num_accepted); a.sampling_num_accepted = nullptr; }
        if (a.sampling_draft_preds)  { (void)hipFree(a.sampling_draft_preds);  a.sampling_draft_preds = nullptr; }
        if (a.root_staging_base)     { (void)hipFree(a.root_staging_base);     a.root_staging_base = nullptr; }
        if (a.vocab_bitmask_host)    { (void)hipHostFree(a.vocab_bitmask_host); a.vocab_bitmask_host = nullptr; }
    }
    a = CommonScratchArena{};
}

} // namespace

// ============================================================================
// RocBlasHandle Implementation
// ============================================================================

int RocBlasHandle::init(hipStream_t stream) {
    if (!g_rocblas_api.ensure_loaded()) return -1;
    lib = g_rocblas_api.lib_handle;
    int st = g_rocblas_api.create_handle(&handle);
    if (st != 0 || !handle) {
        std::fprintf(stderr, "[sybila] ERROR: rocblas_create_handle failed (%d)\n", st);
        return -1;
    }
    st = g_rocblas_api.set_stream(handle, stream);
    if (st != 0) {
        std::fprintf(stderr, "[sybila] ERROR: rocblas_set_stream failed (%d)\n", st);
        destroy();
        return -1;
    }
    bound_stream = stream;
    return 0;
}

void RocBlasHandle::set_stream(hipStream_t stream) {
    if (!handle || !g_rocblas_api.set_stream || stream == bound_stream) return;
    if (g_rocblas_api.set_stream(handle, stream) == 0) {
        bound_stream = stream;
    }
}

void RocBlasHandle::destroy() {
    if (handle && g_rocblas_api.destroy_handle) {
        (void)g_rocblas_api.destroy_handle(handle);
    }
    handle       = nullptr;
    bound_stream = nullptr;
}

void RocBlasHandle::gemm_bf16_nt(const void* A, const void* B, void* C,
                                 int M, int N, int K, bool out_f32,
                                 float alpha, float beta, int lda) {
    if (!handle || !g_rocblas_api.gemm_ex || M <= 0 || N <= 0 || K <= 0) return;
    // Row-major C[M, N] = A[M, K] @ B[N, K]^T <=> Col-major C^T[N, M] = B^T[N, K] @ A^T[K, M]
    const int a_stride = (lda > 0) ? lda : K;
    const int c_type   = out_f32 ? RocBlasApi::kTypeF32R : RocBlasApi::kTypeBf16R;
    (void)g_rocblas_api.gemm_ex(
        handle,
        RocBlasApi::kOpTranspose, // op(B_col) = B^T [N, K]
        RocBlasApi::kOpNone,      // op(A_col) = A^T [K, M]
        N, M, K,
        &alpha,
        B, RocBlasApi::kTypeBf16R, K,
        A, RocBlasApi::kTypeBf16R, a_stride,
        &beta,
        C, c_type, N,
        C, c_type, N,
        RocBlasApi::kTypeF32R,
        RocBlasApi::kAlgoStandard,
        0, 0);
}

// ============================================================================
// Persistent NUMA-Pinned Worker Pool
// ============================================================================

struct GpuContext::Impl {
    struct alignas(64) WorkerSlot {
        std::atomic<uint64_t>           job_gen{0};
        std::atomic<uint64_t>           job_done{0};
        const std::function<void(int)>* fn = nullptr;
    };

    bool   initialized   = false;
    bool   shutdown_done = false;
    int    num_ranks     = 0;
    size_t vram_bytes[kMaxTp] = {};

    std::vector<std::thread> workers;
    WorkerSlot               slots[kMaxTp];
    std::atomic<bool>        stop_flag{false};

    std::atomic<int>      bar_arrived{0};
    std::atomic<uint64_t> bar_gen{0};

    void start_workers(int total, const std::array<int, kMaxTp>& dev_ids) {
        num_ranks = total;
        stop_flag.store(false, std::memory_order_relaxed);
        bar_arrived.store(0, std::memory_order_relaxed);
        bar_gen.store(0, std::memory_order_relaxed);
        for (int r = 0; r < kMaxTp; ++r) {
            slots[r].job_gen.store(0, std::memory_order_relaxed);
            slots[r].job_done.store(0, std::memory_order_relaxed);
            slots[r].fn = nullptr;
        }

        workers.reserve(static_cast<size_t>(total));
        for (int r = 0; r < total; ++r) {
            const int dev  = dev_ids[static_cast<size_t>(r)];
            const int numa = (dev >= 0 && dev < kMaxTp) ? kGpuCpuNuma[dev] : 0;
            workers.emplace_back([this, r, dev, numa]() {
                pin_thread_to_numa(numa, dev);
                (void)hipSetDevice(dev);

                uint64_t next_gen = 1;
                auto& ws = slots[r];
                while (true) {
                    int spins = 0;
                    while (ws.job_gen.load(std::memory_order_acquire) < next_gen) {
                        if (stop_flag.load(std::memory_order_acquire)) return;
                        if (spins < 200000) {
                            cpu_pause();
                            ++spins;
                        } else if (spins < 220000) {
                            std::this_thread::yield();
                            ++spins;
                        } else {
                            std::this_thread::sleep_for(std::chrono::microseconds(50));
                        }
                    }
                    if (stop_flag.load(std::memory_order_acquire)) return;

                    const auto* fn = ws.fn;
                    if (fn) (*fn)(r);

                    ws.job_done.store(next_gen, std::memory_order_release);
                    ++next_gen;
                }
            });
        }
    }

    void stop_workers() {
        if (workers.empty()) return;
        stop_flag.store(true, std::memory_order_release);
        for (int r = 0; r < num_ranks; ++r) {
            slots[r].job_gen.fetch_add(1, std::memory_order_release);
        }
        for (auto& th : workers) {
            if (th.joinable()) th.join();
        }
        workers.clear();
    }

    void parallel_for_range(int r_begin, int r_end, const std::function<void(int)>& fn) {
        if (num_ranks <= 0 || workers.empty()) return;
        r_begin = std::max(0, r_begin);
        r_end   = std::min(num_ranks, r_end);
        if (r_begin >= r_end) return;

        uint64_t targets[kMaxTp] = {};
        for (int r = r_begin; r < r_end; ++r) {
            slots[r].fn = &fn;
            targets[r]  = slots[r].job_gen.load(std::memory_order_relaxed) + 1ULL;
        }
        for (int r = r_begin; r < r_end; ++r) {
            slots[r].job_gen.store(targets[r], std::memory_order_release);
        }

        int spins = 0;
        for (int r = r_begin; r < r_end; ++r) {
            while (slots[r].job_done.load(std::memory_order_acquire) < targets[r]) {
                if (spins < 200000) {
                    cpu_pause();
                    ++spins;
                } else {
                    std::this_thread::yield();
                    spins = 0;
                }
            }
            slots[r].fn = nullptr;
        }
    }

    void parallel_for(const std::function<void(int)>& fn) {
        parallel_for_range(0, num_ranks, fn);
    }

    void barrier() {
        if (num_ranks <= 1) return;
        const uint64_t my_gen = bar_gen.load(std::memory_order_relaxed);
        if (bar_arrived.fetch_add(1, std::memory_order_acq_rel) == num_ranks - 1) {
            bar_arrived.store(0, std::memory_order_relaxed);
            bar_gen.store(my_gen + 1, std::memory_order_release);
        } else {
            int spins = 0;
            while (bar_gen.load(std::memory_order_acquire) == my_gen) {
                if (spins < 500000) {
                    cpu_pause();
                    ++spins;
                } else {
                    std::this_thread::yield();
                    spins = 0;
                }
            }
        }
    }
};

// ============================================================================
// GpuContext Lifecycle
// ============================================================================

GpuContext::GpuContext() = default;

GpuContext::~GpuContext() {
    shutdown();
}

void GpuContext::parallel_for_ranks(const std::function<void(int rank)>& fn) {
    if (impl_) impl_->parallel_for(fn);
}

void GpuContext::parallel_for_stage(int stage, const std::function<void(int rank)>& fn) {
    if (!impl_ || stage < 0 || stage >= pp_size) return;
    impl_->parallel_for_range(stage * tp_size, (stage + 1) * tp_size, fn);
}

void GpuContext::barrier_ranks() {
    if (impl_) impl_->barrier();
}

int GpuContext::collect_rank_writer_streams(int rank, hipStream_t out_streams[4]) const noexcept {
    if (rank < 0 || rank >= kMaxTp) return 0;
    int n = 0;
    auto push_unique = [&](hipStream_t s) {
        if (!s) return;
        for (int i = 0; i < n; ++i) {
            if (out_streams[i] == s) return;
        }
        if (n < 4) out_streams[n++] = s;
    };
    push_unique(main_streams[rank]);
    push_unique(aux_streams[rank]);
    push_unique(main_dec_streams[rank]);
    push_unique(aux_dec_streams[rank]);
    return n;
}

int GpuContext::collect_rank0_writer_streams(hipStream_t out_streams[4]) const noexcept {
    return collect_rank_writer_streams(0, out_streams);
}

bool GpuContext::handoff_stage_activation(int src_stage,
                                          int dst_stage,
                                          int num_tokens,
                                          bool wait_dst_consumed,
                                          bool use_dec_streams) {
    if (num_tokens <= 0 || pp_size <= 1) return true;
    const int src_root = global_rank(src_stage, 0);
    const int dim = (arena[src_root].pp_act_dim > 0)
        ? arena[src_root].pp_act_dim
        : manifest.pp_activation_dim();
    const size_t bytes =
        static_cast<size_t>(num_tokens) * static_cast<size_t>(dim) * sizeof(uint16_t);
    return handoff_stage_activation_bytes(
        src_stage, dst_stage, bytes, nullptr, nullptr, wait_dst_consumed, use_dec_streams);
}

bool GpuContext::handoff_stage_activation_bytes(int src_stage,
                                                int dst_stage,
                                                size_t bytes,
                                                const void* const* src_ptrs,
                                                void* const* dst_ptrs,
                                                bool wait_dst_consumed,
                                                bool use_dec_streams) {
    if (pp_size <= 1 || bytes == 0) return true;
    if (src_stage < 0 || src_stage >= pp_size ||
        dst_stage < 0 || dst_stage >= pp_size ||
        src_stage == dst_stage) {
        return false;
    }

    std::atomic<bool> ok{true};
    // Phase 1: each src_stage worker runs direct async UVA P2P copy -> dst_stage + records event
    parallel_for_stage(src_stage, [&](int src_rank) {
        const int tr       = tp_rank_of(src_rank);
        const int dst_rank = global_rank(dst_stage, tr);
        const int src_dev  = cfg.device_ids[static_cast<size_t>(src_rank)];
        const int dst_dev  = cfg.device_ids[static_cast<size_t>(dst_rank)];
        const hipStream_t src_st =
            (use_dec_streams && track_a_streams_ready && main_dec_streams[src_rank])
                ? main_dec_streams[src_rank]
                : main_streams[src_rank];

        const void* sp = (src_ptrs && src_ptrs[tr]) ? src_ptrs[tr] : arena[src_rank].pp_act_out;
        void*       dp = (dst_ptrs && dst_ptrs[tr]) ? dst_ptrs[tr] : arena[dst_rank].pp_act_in;
        if (!sp || !dp) {
            ok.store(false, std::memory_order_relaxed);
            return;
        }
        if (wait_dst_consumed && pp_stage_done_ev[dst_rank]) {
            (void)hipStreamWaitEvent(src_st, pp_stage_done_ev[dst_rank], 0);
        }
        if (hipMemcpyPeerAsync(dp, dst_dev, sp, src_dev, bytes, src_st) != hipSuccess ||
            hipEventRecord(pp_handoff_ev[src_rank], src_st) != hipSuccess) {
            ok.store(false, std::memory_order_relaxed);
        }
    });
    if (!ok.load(std::memory_order_acquire)) return false;

    // Phase 2: each dst_stage worker waits GPU-side on src_rank's handoff event (0 host sync!)
    parallel_for_stage(dst_stage, [&](int dst_rank) {
        const int tr       = tp_rank_of(dst_rank);
        const int src_rank = global_rank(src_stage, tr);
        const hipStream_t dst_st =
            (use_dec_streams && track_a_streams_ready && main_dec_streams[dst_rank])
                ? main_dec_streams[dst_rank]
                : main_streams[dst_rank];
        if (hipStreamWaitEvent(dst_st, pp_handoff_ev[src_rank], 0) != hipSuccess) {
            ok.store(false, std::memory_order_relaxed);
        }
    });
    return ok.load(std::memory_order_acquire);
}

size_t GpuContext::device_total_vram_bytes(int rank) const noexcept {
    if (!impl_ || rank < 0 || rank >= kMaxTp) return 0;
    return impl_->vram_bytes[rank];
}

bool GpuContext::init(const EngineConfig& config,
                      const ModelManifest& manifest_in,
                      int mtp_state_dim,
                      size_t extra_arch_arena_bytes,
                      int pp_act_dim_in) {
    if (impl_ && impl_->initialized) return true;

    const auto t0 = std::chrono::steady_clock::now();
    cfg         = config;
    manifest    = manifest_in;
    tp_size     = cfg.tp_size;
    pp_size     = (cfg.pp_size > 0) ? cfg.pp_size : 1;
    cfg.pp_size = pp_size;
    total_ranks = pp_size * tp_size;

    if (tp_size != 1 && tp_size != 2 && tp_size != 4 && tp_size != 8) {
        std::fprintf(stderr, "[sybila] ERROR: Unsupported tp_size=%d (must be 1, 2, 4, or 8)\n", tp_size);
        return false;
    }
    if (pp_size != 1 && pp_size != 2 && pp_size != 4 && pp_size != 8) {
        std::fprintf(stderr, "[sybila] ERROR: Unsupported pp_size=%d (must be 1, 2, 4, or 8)\n", pp_size);
        return false;
    }
    if (total_ranks <= 0 || total_ranks > kMaxTp) {
        std::fprintf(stderr, "[sybila] ERROR: pp_size(%d) * tp_size(%d) = %d exceeds max %d GPUs\n",
                     pp_size, tp_size, total_ranks, kMaxTp);
        return false;
    }

    int dev_count = 0;
    hipError_t derr = hipGetDeviceCount(&dev_count);
    if (derr != hipSuccess || dev_count <= 0) {
        std::fprintf(stderr, "[sybila] ERROR: hipGetDeviceCount failed (count=%d, %s)\n",
                     dev_count, hipGetErrorString(derr));
        return false;
    }

    for (int i = 0; i < total_ranks; ++i) {
        const int dev = cfg.device_ids[static_cast<size_t>(i)];
        if (dev < 0 || dev >= dev_count) {
            std::fprintf(stderr, "[sybila] ERROR: device_ids[%d]=%d out of range [0, %d)\n",
                         i, dev, dev_count);
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (cfg.device_ids[static_cast<size_t>(j)] == dev) {
                std::fprintf(stderr, "[sybila] ERROR: Duplicate device_id=%d\n", dev);
                return false;
            }
        }
    }

    impl_ = std::make_unique<Impl>();

    // 0. Select multi-rack kernel backend via OpTable (auto -> detected arch, or --kernel-backend / $SYBILA_KERNEL_BACKEND)
    if (hipSetDevice(cfg.device_ids[0]) != hipSuccess) return false;
    {
        const char* req_backend = (cfg.kernel_backend.empty() || cfg.kernel_backend == "auto")
            ? nullptr
            : cfg.kernel_backend.c_str();
        if (sybila_kernel_set_backend(req_backend) != 0) {
            std::fprintf(stderr, "[sybila] WARNING: Requested kernel_backend='%s' unavailable; active='%s' (arch='%s')\n",
                         cfg.kernel_backend.c_str(),
                         sybila_kernel_active_backend(),
                         sybila_kernel_detected_arch());
        }
    }

    // 1. Enable all-pairs direct UVA P2P across ALL total_ranks (intra-stage + inter-stage!)
    for (int i = 0; i < total_ranks; ++i) {
        const int di = cfg.device_ids[static_cast<size_t>(i)];
        if (hipSetDevice(di) != hipSuccess) return false;
        size_t free_b = 0, total_b = 0;
        (void)hipMemGetInfo(&free_b, &total_b);
        impl_->vram_bytes[i] = total_b;

        for (int j = 0; j < total_ranks; ++j) {
            if (i == j) continue;
            const int dj = cfg.device_ids[static_cast<size_t>(j)];
            int can = 0;
            if (hipDeviceCanAccessPeer(&can, di, dj) == hipSuccess && can) {
                hipError_t pe = hipDeviceEnablePeerAccess(dj, 0);
                if (pe == hipErrorPeerAccessAlreadyEnabled) {
                    (void)hipGetLastError();
                }
            }
        }
    }

    // 2. Start NUMA-pinned spin workers for all total_ranks
    impl_->start_workers(total_ranks, cfg.device_ids);

    const int max_reqs       = std::clamp(cfg.max_batch_size, 1, kMaxBatchSize);
    const int max_dec_toks   = std::max(max_reqs * (kMaxSpecK + 1), kRingMinRows);
    const int max_toks       = std::max({cfg.max_batched_tokens, cfg.prefill_chunk_size,
                                         max_dec_toks, kRingMinRows});
    const int hidden_size    = std::max(manifest.hidden_size, 1024);
    const int eff_mtp_dim    = (mtp_state_dim > 0) ? mtp_state_dim : hidden_size;
    const int eff_pp_act_dim = (pp_act_dim_in > 0) ? pp_act_dim_in : manifest.pp_activation_dim();
    const int vocab_size     = std::max(manifest.vocab_size, 1024);
    const int vocab_local    = cfg.vocab_local(manifest);
    const int ring_max_dim   = std::max(manifest.xgmi_max_dim(), hidden_size);
    const int xgmi_rows      = std::max(max_toks, 8 * kRingMaxToks); // >= 512 rows for 8-slot kRing64!
    const int root           = last_stage_root();

    std::atomic<bool> init_ok{true};
    std::atomic<bool> all_track_a_ok{cfg.enable_track_a_cumask};

    parallel_for_ranks([&](int rank) {
        const int dev     = cfg.device_ids[static_cast<size_t>(rank)];
        const int stage   = stage_of(rank);
        const int tr      = tp_rank_of(rank);
        const bool is_root = (rank == root);
        if (hipSetDevice(dev) != hipSuccess) {
            init_ok.store(false);
            return;
        }

        // Streams & events
        if (hipStreamCreateWithFlags(&main_streams[rank], hipStreamNonBlocking) != hipSuccess ||
            hipStreamCreateWithFlags(&aux_streams[rank],  hipStreamNonBlocking) != hipSuccess ||
            hipStreamCreateWithFlags(&dma_streams[rank],  hipStreamNonBlocking) != hipSuccess) {
            init_ok.store(false);
            return;
        }
        if (hipEventCreateWithFlags(&aux_fork_ev[rank], hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&aux_join_ev[rank], hipEventDisableTiming) != hipSuccess) {
            init_ok.store(false);
            return;
        }
        for (int e = 0; e < 64; ++e) {
            (void)hipEventCreateWithFlags(&aux_fork_ev_ring[rank][e], hipEventDisableTiming);
            (void)hipEventCreateWithFlags(&aux_join_ev_ring[rank][e], hipEventDisableTiming);
        }
        for (int e = 0; e < kMaxSpecK + 2; ++e) {
            (void)hipEventCreateWithFlags(&logits_done_ev[rank][e], hipEventDisableTiming);
        }
        if (is_root) {
            for (int e = 0; e < kMaxSpecK + 2; ++e) {
                (void)hipEventCreateWithFlags(&sample_done_ev[e], hipEventDisableTiming);
            }
        }
        if (pp_size > 1) {
            if (hipEventCreateWithFlags(&pp_handoff_ev[rank], hipEventDisableTiming) != hipSuccess ||
                hipEventCreateWithFlags(&pp_stage_done_ev[rank], hipEventDisableTiming) != hipSuccess) {
                init_ok.store(false);
                return;
            }
        }

        // Optional Track-A-v2 CU-masked decode streams (disjoint CU masks!)
        if (cfg.enable_track_a_cumask) {
            int total_cus = 104;
            (void)hipDeviceGetAttribute(&total_cus, hipDeviceAttributeMultiprocessorCount, dev);
            const int main_cus = std::clamp(cfg.track_a_main_cus, 64, std::max(64, total_cus - 8));
            const int mhc_cus  = 4;
            const int aux_cus  = std::max(4, total_cus - main_cus - mhc_cus);
            bool ok_ta = create_cumask_stream(&main_dec_streams[rank], 0, main_cus, total_cus) &&
                         create_cumask_stream(&mhc_dec_streams[rank], main_cus, mhc_cus, total_cus) &&
                         create_cumask_stream(&aux_dec_streams[rank], main_cus + mhc_cus, aux_cus, total_cus);
            if (!ok_ta) all_track_a_ok.store(false);
        }

        // Dynamic rocBLAS handle bound to main_streams[rank]
        if (rocblas[rank].init(main_streams[rank]) != 0) {
            init_ok.store(false);
            return;
        }

        // 64-bit wrap-free kRing64 xGMI buffers
        const size_t xgmi_bytes =
            static_cast<size_t>(xgmi_rows) * static_cast<size_t>(ring_max_dim) * sizeof(float);
        auto& xb = xgmi[rank];
        if (alloc_finegrained(&xb.b0, xgmi_bytes) != hipSuccess ||
            alloc_finegrained(&xb.b1, xgmi_bytes) != hipSuccess ||
            alloc_finegrained(&xb.b2, xgmi_bytes) != hipSuccess ||
            alloc_uncached(reinterpret_cast<void**>(&xb.flags), 512ULL * sizeof(uint64_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&xb.seq_cnt), sizeof(uint64_t)) != hipSuccess) {
            init_ok.store(false);
            return;
        }
        (void)hipMemsetAsync(xb.flags,   0, 512ULL * sizeof(uint64_t), main_streams[rank]);
        (void)hipMemsetAsync(xb.seq_cnt, 0, sizeof(uint64_t),          main_streams[rank]);

        // Carve unified fixed-address CommonScratchArena (0 runtime hipMalloc!)
        auto& ar = arena[rank];
        ar.max_toks      = max_toks;
        ar.max_dec_toks  = max_dec_toks;
        ar.max_reqs      = max_reqs;
        ar.hidden_size   = hidden_size;
        ar.mtp_state_dim = eff_mtp_dim;
        ar.pp_act_dim    = eff_pp_act_dim;
        ar.bitmask_words = std::max(1, manifest.prompt_seen_words());

        size_t off = 0;
        auto plan = [&](size_t bytes) -> size_t {
            const size_t cur = align_up(off, 256);
            off = cur + align_up(bytes, 256);
            return cur;
        };

        const size_t off_step_ids     = plan(static_cast<size_t>(max_toks) * sizeof(int32_t));
        const size_t off_step_pos     = plan(static_cast<size_t>(max_toks) * sizeof(int64_t));
        const size_t off_step_kv      = plan(static_cast<size_t>(max_toks) * sizeof(int64_t));
        const size_t off_step_treq    = plan(static_cast<size_t>(max_toks) * sizeof(int32_t));
        const size_t off_step_rslots  = plan(static_cast<size_t>(max_reqs) * sizeof(int32_t));
        const size_t off_step_qsl     = plan(static_cast<size_t>(max_reqs + 1) * sizeof(int32_t));
        const size_t off_mrope_3d       = plan(static_cast<size_t>(max_toks) * 3ULL * sizeof(int64_t));
        const size_t off_rope_delta     = plan(static_cast<size_t>(max_toks) * sizeof(int64_t));
        const size_t off_mtp_rope_delta = plan(static_cast<size_t>(max_reqs) * sizeof(int64_t));

        const size_t off_vis_embeds   = plan(static_cast<size_t>(max_toks + 1) * static_cast<size_t>(hidden_size) * sizeof(uint16_t));
        const size_t off_vis_map      = plan(static_cast<size_t>(max_toks) * sizeof(int32_t));
        const size_t off_pf_prev_h    = plan(static_cast<size_t>(max_reqs) * static_cast<size_t>(eff_mtp_dim) * sizeof(uint16_t));
        const size_t off_pf_final_x   = plan(static_cast<size_t>(max_reqs) * static_cast<size_t>(hidden_size) * sizeof(uint16_t));

        // 32 MiB unified indexer scratch (DSA / QSA / MLA!) + router_logits_f32 + router_done_cnt[64]
        const size_t off_idx_scratch   = plan(kIndexerScratchBytes);
        const size_t off_router_logits = plan(static_cast<size_t>(max_dec_toks) * 512ULL * sizeof(float));
        const size_t off_router_done   = plan(64ULL * sizeof(int32_t));
        const size_t off_arch_scratch  = plan(extra_arch_arena_bytes);

        const size_t off_lm_best      = plan(static_cast<size_t>(max_dec_toks) * sizeof(uint64_t));
        const size_t off_preds        = plan(static_cast<size_t>(max_dec_toks) * sizeof(int32_t));
        const size_t off_mtp_ha       = plan(static_cast<size_t>(max_toks) * static_cast<size_t>(eff_mtp_dim) * sizeof(uint16_t));
        const size_t off_mtp_hb       = plan(static_cast<size_t>(max_toks) * static_cast<size_t>(eff_mtp_dim) * sizeof(uint16_t));
        const size_t off_mtp_cur_h    = plan(static_cast<size_t>(max_reqs) * static_cast<size_t>(eff_mtp_dim) * sizeof(uint16_t));
        const size_t off_mtp_saved_h  = plan(static_cast<size_t>(max_toks) * static_cast<size_t>(eff_mtp_dim) * sizeof(uint16_t));
        const size_t off_mtp_eids     = plan(static_cast<size_t>(max_toks) * sizeof(int32_t));
        const size_t off_mtp_epos     = plan(static_cast<size_t>(max_toks) * sizeof(int64_t));
        const size_t off_mtp_ekv      = plan(static_cast<size_t>(max_toks) * sizeof(int64_t));
        const size_t off_mtp_epreds   = plan(static_cast<size_t>(max_toks) * sizeof(int32_t));
        const size_t off_mtp_cids     = plan(static_cast<size_t>(max_reqs) * sizeof(int32_t));
        const size_t off_mtp_cpos     = plan(static_cast<size_t>(max_reqs) * sizeof(int64_t));
        const size_t off_mtp_ckv      = plan(static_cast<size_t>(max_reqs) * sizeof(int64_t));
        const size_t off_mtp_spreds   = plan(static_cast<size_t>(max_reqs) * sizeof(int32_t));
        const size_t off_draft_toks   = plan(static_cast<size_t>(max_reqs) * static_cast<size_t>(kMaxSpecK) * sizeof(int32_t));
        const size_t off_next_anchor  = plan(static_cast<size_t>(max_reqs) * sizeof(int32_t));
        const size_t off_emitted      = plan(static_cast<size_t>(max_dec_toks) * sizeof(int32_t));
        const size_t off_nacc         = plan(static_cast<size_t>(max_reqs) * sizeof(int32_t));
        const size_t off_dev_ring_seq = plan(sizeof(uint64_t));

        size_t off_full_logits = 0, off_draft_probs = 0, off_seen_bits = 0,
               off_gen_counts = 0, off_samp_argmax = 0, off_samp_descs = 0;
        if (is_root) {
            off_full_logits = plan(static_cast<size_t>(max_dec_toks) * static_cast<size_t>(vocab_size) * sizeof(float));
            // Keyed strictly by permanent req_slot [max_reqs, kMaxSpecK, vocab_size] (Audit Fix D3!)
            off_draft_probs = plan(static_cast<size_t>(max_reqs) * static_cast<size_t>(kMaxSpecK) *
                                   static_cast<size_t>(vocab_size) * sizeof(float));
            off_seen_bits   = plan(static_cast<size_t>(max_reqs) * static_cast<size_t>(manifest.prompt_seen_words()) * sizeof(uint32_t));
            off_gen_counts  = plan(static_cast<size_t>(max_reqs) * static_cast<size_t>(vocab_size) * sizeof(uint16_t));
            off_samp_argmax = plan(static_cast<size_t>(max_dec_toks) * sizeof(int32_t));
            off_samp_descs  = plan(static_cast<size_t>(max_reqs) * sizeof(SybilaSlotSamplingDesc));
        }

        ar.total_bytes = off;
        if (hipMalloc(&ar.base, ar.total_bytes) != hipSuccess) {
            init_ok.store(false);
            return;
        }
        (void)hipMemsetAsync(ar.base, 0, ar.total_bytes, main_streams[rank]);

        auto ptr_at = [&](size_t o) -> void* {
            return static_cast<uint8_t*>(ar.base) + o;
        };
        ar.step_input_ids      = static_cast<int32_t*>(ptr_at(off_step_ids));
        ar.step_positions      = static_cast<int64_t*>(ptr_at(off_step_pos));
        ar.step_kv_slots       = static_cast<int64_t*>(ptr_at(off_step_kv));
        ar.step_tok_req_slot   = static_cast<int32_t*>(ptr_at(off_step_treq));
        ar.step_req_slots      = static_cast<int32_t*>(ptr_at(off_step_rslots));
        ar.step_q_start_loc    = static_cast<int32_t*>(ptr_at(off_step_qsl));
        ar.step_mrope_pos_3d   = static_cast<int64_t*>(ptr_at(off_mrope_3d));
        ar.step_rope_delta_dev = static_cast<int64_t*>(ptr_at(off_rope_delta));
        ar.mtp_rope_delta_dev  = static_cast<int64_t*>(ptr_at(off_mtp_rope_delta));

        ar.vis_embeds          = ptr_at(off_vis_embeds);
        ar.vis_map             = static_cast<int32_t*>(ptr_at(off_vis_map));
        ar.prefill_prev_h      = ptr_at(off_pf_prev_h);
        ar.prefill_final_x     = ptr_at(off_pf_final_x);

        ar.indexer_scratch       = ptr_at(off_idx_scratch);
        ar.indexer_scratch_bytes = kIndexerScratchBytes;
        ar.router_logits_f32     = static_cast<float*>(ptr_at(off_router_logits));
        ar.router_done_cnt       = static_cast<int32_t*>(ptr_at(off_router_done));
        ar.arch_scratch          = (extra_arch_arena_bytes > 0) ? ptr_at(off_arch_scratch) : nullptr;
        ar.arch_scratch_bytes    = extra_arch_arena_bytes;

        ar.lm_row_best         = static_cast<uint64_t*>(ptr_at(off_lm_best));
        ar.pred_tokens         = static_cast<int32_t*>(ptr_at(off_preds));
        ar.mtp_h_a             = ptr_at(off_mtp_ha);
        ar.mtp_h_b             = ptr_at(off_mtp_hb);
        ar.mtp_cur_h           = ptr_at(off_mtp_cur_h);
        ar.mtp_saved_target_h  = ptr_at(off_mtp_saved_h);
        ar.mtp_ext_ids         = static_cast<int32_t*>(ptr_at(off_mtp_eids));
        ar.mtp_ext_pos         = static_cast<int64_t*>(ptr_at(off_mtp_epos));
        ar.mtp_ext_kv_slots    = static_cast<int64_t*>(ptr_at(off_mtp_ekv));
        ar.mtp_ext_preds       = static_cast<int32_t*>(ptr_at(off_mtp_epreds));
        ar.mtp_cur_ids         = static_cast<int32_t*>(ptr_at(off_mtp_cids));
        ar.mtp_cur_pos         = static_cast<int64_t*>(ptr_at(off_mtp_cpos));
        ar.mtp_cur_kv_slots    = static_cast<int64_t*>(ptr_at(off_mtp_ckv));
        ar.mtp_step_preds      = static_cast<int32_t*>(ptr_at(off_mtp_spreds));
        ar.draft_tokens        = static_cast<int32_t*>(ptr_at(off_draft_toks));
        ar.next_anchor_ids     = static_cast<int32_t*>(ptr_at(off_next_anchor));
        ar.emitted_ids         = static_cast<int32_t*>(ptr_at(off_emitted));
        ar.num_accepted        = static_cast<int32_t*>(ptr_at(off_nacc));
        ar.dev_ring_seq        = static_cast<uint64_t*>(ptr_at(off_dev_ring_seq));

        // Hybrid PP x TP activation buffers (0 bytes allocated when pp_size == 1!)
        if (pp_size > 1) {
            const size_t pp_bytes =
                static_cast<size_t>(max_toks) * static_cast<size_t>(eff_pp_act_dim) * sizeof(uint16_t);
            if (stage > 0) {
                if (alloc_finegrained(&ar.pp_act_in, pp_bytes) != hipSuccess) {
                    init_ok.store(false);
                    return;
                }
                (void)hipMemsetAsync(ar.pp_act_in, 0, pp_bytes, main_streams[rank]);
            }
            if (stage + 1 < pp_size) {
                if (hipMalloc(&ar.pp_act_out, pp_bytes) != hipSuccess) {
                    init_ok.store(false);
                    return;
                }
                (void)hipMemsetAsync(ar.pp_act_out, 0, pp_bytes, main_streams[rank]);
            }
        }

        // Finegrained UVA local_logits_f32 on last stage ranks (all ranks when pp_size == 1)
        if (is_last_stage(rank)) {
            const size_t local_logits_bytes =
                static_cast<size_t>(max_dec_toks) * static_cast<size_t>(vocab_local) * sizeof(float);
            if (alloc_finegrained(reinterpret_cast<void**>(&ar.local_logits_f32), local_logits_bytes) != hipSuccess) {
                init_ok.store(false);
                return;
            }
        }

        if (is_root) {
            ar.full_logits_f32  = static_cast<float*>(ptr_at(off_full_logits));
            ar.draft_probs_f32  = static_cast<float*>(ptr_at(off_draft_probs));
            ar.prompt_seen_bits = static_cast<uint32_t*>(ptr_at(off_seen_bits));
            ar.gen_token_counts = static_cast<uint16_t*>(ptr_at(off_gen_counts));
            ar.sampling_argmax  = static_cast<int32_t*>(ptr_at(off_samp_argmax));
            ar.sampling_descs   = static_cast<SybilaSlotSamplingDesc*>(ptr_at(off_samp_descs));

            if (alloc_finegrained(reinterpret_cast<void**>(&ar.sampling_emitted_ids),
                                  static_cast<size_t>(max_dec_toks) * sizeof(int32_t)) != hipSuccess ||
                alloc_finegrained(reinterpret_cast<void**>(&ar.sampling_num_accepted),
                                  static_cast<size_t>(max_reqs) * sizeof(int32_t)) != hipSuccess ||
                alloc_finegrained(reinterpret_cast<void**>(&ar.sampling_draft_preds),
                                  static_cast<size_t>(max_reqs) * sizeof(int32_t)) != hipSuccess) {
                init_ok.store(false);
                return;
            }

            // Host-pinned coherent burst ring (64-bit seq!)
            const size_t ring_toks_bytes =
                static_cast<size_t>(kRingDepth) * static_cast<size_t>(max_reqs) *
                static_cast<size_t>(kMaxSpecK + 1) * sizeof(int32_t);
            const size_t ring_nacc_bytes =
                static_cast<size_t>(kRingDepth) * static_cast<size_t>(max_reqs) * sizeof(int32_t);
            if (hipHostMalloc(reinterpret_cast<void**>(&ar.pinned_ring_toks), ring_toks_bytes, hipHostMallocMapped) != hipSuccess ||
                hipHostMalloc(reinterpret_cast<void**>(&ar.pinned_ring_nacc), ring_nacc_bytes, hipHostMallocMapped) != hipSuccess ||
                hipHostMalloc(reinterpret_cast<void**>(&ar.pinned_ring_seq),  sizeof(uint64_t), hipHostMallocMapped) != hipSuccess ||
                hipHostMalloc(reinterpret_cast<void**>(&ar.device_stop_flag), sizeof(uint32_t), hipHostMallocMapped) != hipSuccess ||
                hipHostMalloc(reinterpret_cast<void**>(&ar.pinned_eos_ids),   16ULL * sizeof(int32_t), hipHostMallocMapped) != hipSuccess) {
                init_ok.store(false);
                return;
            }
            if (pp_size > 1) {
                const size_t mb_draft_bytes =
                    static_cast<size_t>(pp_size) * static_cast<size_t>(max_reqs) *
                    static_cast<size_t>(kMaxSpecK) * sizeof(int32_t);
                if (hipHostMalloc(reinterpret_cast<void**>(&ar.pinned_mb_drafts),
                                  mb_draft_bytes, hipHostMallocMapped) != hipSuccess) {
                    init_ok.store(false);
                    return;
                }
                std::memset(ar.pinned_mb_drafts, 0, mb_draft_bytes);
            }
            std::memset(ar.pinned_ring_toks, 0, ring_toks_bytes);
            std::memset(ar.pinned_ring_nacc, 0, ring_nacc_bytes);
            *ar.pinned_ring_seq  = 0ULL;
            *ar.device_stop_flag = 0u;
            std::memset(ar.pinned_eos_ids, 0, 16ULL * sizeof(int32_t));
            if (!manifest.eos_token_ids.empty()) {
                const size_t n_eos = std::min<size_t>(manifest.eos_token_ids.size(), 16ULL);
                for (size_t i = 0; i < n_eos; ++i) {
                    ar.pinned_eos_ids[i] = manifest.eos_token_ids[i];
                }
            } else if (manifest.eos_token_id >= 0) {
                ar.pinned_eos_ids[0] = manifest.eos_token_id;
            }
        }

        // Wait for all ranks to allocate xGMI & local_logits buffers before populating peer tables!
        barrier_ranks();
        if (!init_ok.load()) return;

        // Per-stage independent tp_size-wide xGMI peer table (rank = tp_rank within stage!)
        auto& xp = xgmi_peers[rank];
        std::memset(&xp, 0, sizeof(xp));
        xp.tp_size       = tp_size;
        xp.rank          = tr;
        xp.ring_max_dim  = ring_max_dim;
        xp.ring_max_rows = xgmi_rows;
        std::array<int, kMaxTp> stage_devs{};
        for (int j = 0; j < tp_size; ++j) {
            const int peer_g = global_rank(stage, j);
            xp.b0[j]      = xgmi[peer_g].b0;
            xp.b1[j]      = xgmi[peer_g].b1;
            xp.b2[j]      = xgmi[peer_g].b2;
            xp.flags[j]   = xgmi[peer_g].flags;
            stage_devs[static_cast<size_t>(j)] = cfg.device_ids[static_cast<size_t>(peer_g)];
        }
        compute_xgmi_peers(tp_size, tr, stage_devs,
                           xp.peer1, xp.peer2, xp.peer3, xp.topo_mode);

        if (is_root) {
            std::memset(&logits_peers, 0, sizeof(logits_peers));
            logits_peers.tp_size     = tp_size;
            logits_peers.vocab_local = vocab_local;
            logits_peers.vocab_size  = vocab_size;
            for (int j = 0; j < tp_size; ++j) {
                logits_peers.local_logits[j] = arena[global_rank(pp_size - 1, j)].local_logits_f32;
            }
        }

        // Pre-warm rocBLAS / Tensile libraries ONCE at init (eliminates 3.4s cold TTFT spike!)
        if (g_rocblas_api.initialize) {
            g_rocblas_api.initialize();
        }
        if (ar.indexer_scratch && ar.indexer_scratch_bytes >= 64ULL * 1024ULL) {
            uint8_t* warm_a = static_cast<uint8_t*>(ar.indexer_scratch);
            uint8_t* warm_b = warm_a + 16384;
            uint8_t* warm_c = warm_a + 32768;
            rocblas[rank].gemm_bf16_nt(warm_a, warm_b, warm_c, 64, 64, 64, /*out_f32=*/false);
            rocblas[rank].gemm_bf16_nt(warm_a, warm_b, warm_c, 64, 64, 64, /*out_f32=*/true);
            (void)hipMemsetAsync(warm_a, 0, 64ULL * 1024ULL, main_streams[rank]);
        }
        (void)hipStreamSynchronize(main_streams[rank]);
    });

    if (!init_ok.load()) {
        shutdown();
        return false;
    }

    if (!alloc_root_staging_buffers()) {
        std::fprintf(stderr, "[sybila] ERROR: GpuContext::alloc_root_staging_buffers failed\n");
        shutdown();
        return false;
    }

    track_a_streams_ready = cfg.enable_track_a_cumask && all_track_a_ok.load();
    impl_->initialized    = true;

    const double elapsed_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "[sybila] GpuContext initialized in %.2fs: family=%s backend=%s (arch=%s) PP=%d x TP=%d (%d GPUs, 1-proc UVA P2P, kRing64), "
        "arena=%.2f MiB/GPU, idx_scratch=32 MiB, ring_max_dim=%d, pp_act_dim=%d, track_a=%d\n",
        elapsed_s, model_family_name(manifest.family),
        sybila_kernel_active_backend(), sybila_kernel_detected_arch(),
        pp_size, tp_size, total_ranks,
        static_cast<double>(arena[root].total_bytes) / (1024.0 * 1024.0),
        ring_max_dim, eff_pp_act_dim, track_a_streams_ready ? 1 : 0);
    return true;
}

bool GpuContext::alloc_root_staging_buffers() {
    const int root = last_stage_root();
    if (root < 0 || root >= kMaxTp) return false;
    auto& ar = arena[root];
    if (ar.root_staging_base != nullptr && ar.vocab_bitmask_host != nullptr) {
        return true;
    }
    if (ar.root_staging_base != nullptr || ar.vocab_bitmask_host != nullptr) {
        free_root_staging_buffers();
    }

    const int dev = cfg.device_ids[static_cast<size_t>(root)];
    if (hipSetDevice(dev) != hipSuccess) return false;

    const int max_reqs     = std::max(1, ar.max_reqs);
    const int max_dec_toks = std::max(1, ar.max_dec_toks);
    const int bm_words     = std::max(1, manifest.prompt_seen_words());
    ar.bitmask_words       = bm_words;

    size_t off = 0;
    auto plan = [&](size_t bytes) -> size_t {
        const size_t cur = align_up(off, 256);
        off = cur + align_up(bytes, 256);
        return cur;
    };

    const size_t bm_bytes       = static_cast<size_t>(max_reqs) * static_cast<size_t>(bm_words) * sizeof(uint32_t);
    const size_t off_bm         = plan(bm_bytes);
    const size_t off_bias_ids   = plan(static_cast<size_t>(max_reqs) * static_cast<size_t>(max_logit_bias_per_req) * sizeof(int32_t));
    const size_t off_bias_vals  = plan(static_cast<size_t>(max_reqs) * static_cast<size_t>(max_logit_bias_per_req) * sizeof(float));
    const size_t off_bias_cnts  = plan(static_cast<size_t>(max_reqs) * sizeof(int32_t));
    const size_t off_lp_cids    = plan(static_cast<size_t>(max_dec_toks) * sizeof(int32_t));
    const size_t off_lp_chosen  = plan(static_cast<size_t>(max_dec_toks) * sizeof(float));
    const size_t off_lp_top_ids = plan(static_cast<size_t>(max_dec_toks) * static_cast<size_t>(max_top_logprobs) * sizeof(int32_t));
    const size_t off_lp_top_val = plan(static_cast<size_t>(max_dec_toks) * static_cast<size_t>(max_top_logprobs) * sizeof(float));

    if (hipMalloc(&ar.root_staging_base, off) != hipSuccess) {
        free_root_staging_buffers();
        return false;
    }

    auto ptr_at = [&](size_t o) -> void* {
        return static_cast<uint8_t*>(ar.root_staging_base) + o;
    };
    ar.vocab_bitmask_dev      = static_cast<uint32_t*>(ptr_at(off_bm));
    ar.logit_bias_ids_dev     = static_cast<int32_t*>(ptr_at(off_bias_ids));
    ar.logit_bias_vals_dev    = static_cast<float*>(ptr_at(off_bias_vals));
    ar.logit_bias_counts_dev  = static_cast<int32_t*>(ptr_at(off_bias_cnts));
    ar.logprob_chosen_ids_dev = static_cast<int32_t*>(ptr_at(off_lp_cids));
    ar.chosen_logprobs_dev    = static_cast<float*>(ptr_at(off_lp_chosen));
    ar.top_logprob_ids_dev    = static_cast<int32_t*>(ptr_at(off_lp_top_ids));
    ar.top_logprob_vals_dev   = static_cast<float*>(ptr_at(off_lp_top_val));

    const hipStream_t st = main_streams[root];
    (void)hipMemsetAsync(ar.root_staging_base, 0, off, st);
    (void)hipMemsetAsync(ar.vocab_bitmask_dev, 0xFF, bm_bytes, st);

    if (hipHostMalloc(reinterpret_cast<void**>(&ar.vocab_bitmask_host), bm_bytes, hipHostMallocMapped) != hipSuccess) {
        free_root_staging_buffers();
        return false;
    }
    std::memset(ar.vocab_bitmask_host, 0xFF, bm_bytes);
    (void)hipStreamSynchronize(st);
    return true;
}

void GpuContext::free_root_staging_buffers() {
    const int root = last_stage_root();
    if (root < 0 || root >= kMaxTp) return;
    auto& ar = arena[root];
    if (ar.root_staging_base == nullptr && ar.vocab_bitmask_host == nullptr) return;

    const int dev = cfg.device_ids[static_cast<size_t>(root)];
    (void)hipSetDevice(dev);
    if (main_streams[root]) {
        (void)hipStreamSynchronize(main_streams[root]);
    }
    if (ar.root_staging_base != nullptr) {
        (void)hipFree(ar.root_staging_base);
        ar.root_staging_base = nullptr;
    }
    if (ar.vocab_bitmask_host != nullptr) {
        (void)hipHostFree(ar.vocab_bitmask_host);
        ar.vocab_bitmask_host = nullptr;
    }
    ar.vocab_bitmask_dev      = nullptr;
    ar.logit_bias_ids_dev     = nullptr;
    ar.logit_bias_vals_dev    = nullptr;
    ar.logit_bias_counts_dev  = nullptr;
    ar.logprob_chosen_ids_dev = nullptr;
    ar.chosen_logprobs_dev    = nullptr;
    ar.top_logprob_ids_dev    = nullptr;
    ar.top_logprob_vals_dev   = nullptr;
}

void GpuContext::shutdown() {
    if (!impl_ || impl_->shutdown_done) return;
    impl_->shutdown_done = true;

    if (!impl_->workers.empty()) {
        const int root = last_stage_root();
        parallel_for_ranks([&](int rank) {
            const int dev      = cfg.device_ids[static_cast<size_t>(rank)];
            const bool is_root = (rank == root);
            (void)hipSetDevice(dev);

            if (main_streams[rank])     (void)hipStreamSynchronize(main_streams[rank]);
            if (aux_streams[rank])      (void)hipStreamSynchronize(aux_streams[rank]);
            if (dma_streams[rank])      (void)hipStreamSynchronize(dma_streams[rank]);
            if (main_dec_streams[rank]) (void)hipStreamSynchronize(main_dec_streams[rank]);
            if (mhc_dec_streams[rank])  (void)hipStreamSynchronize(mhc_dec_streams[rank]);
            if (aux_dec_streams[rank])  (void)hipStreamSynchronize(aux_dec_streams[rank]);

            rocblas[rank].destroy();
            free_rank_arena(arena[rank], is_root);
            free_rank_xgmi(xgmi[rank]);
            std::memset(&xgmi_peers[rank], 0, sizeof(xgmi_peers[rank]));

            if (aux_fork_ev[rank])      { (void)hipEventDestroy(aux_fork_ev[rank]);      aux_fork_ev[rank] = nullptr; }
            if (aux_join_ev[rank])      { (void)hipEventDestroy(aux_join_ev[rank]);      aux_join_ev[rank] = nullptr; }
            if (pp_handoff_ev[rank])    { (void)hipEventDestroy(pp_handoff_ev[rank]);    pp_handoff_ev[rank] = nullptr; }
            if (pp_stage_done_ev[rank]) { (void)hipEventDestroy(pp_stage_done_ev[rank]); pp_stage_done_ev[rank] = nullptr; }
            for (int e = 0; e < 64; ++e) {
                if (aux_fork_ev_ring[rank][e]) { (void)hipEventDestroy(aux_fork_ev_ring[rank][e]); aux_fork_ev_ring[rank][e] = nullptr; }
                if (aux_join_ev_ring[rank][e]) { (void)hipEventDestroy(aux_join_ev_ring[rank][e]); aux_join_ev_ring[rank][e] = nullptr; }
            }
            for (int e = 0; e < kMaxSpecK + 2; ++e) {
                if (logits_done_ev[rank][e]) { (void)hipEventDestroy(logits_done_ev[rank][e]); logits_done_ev[rank][e] = nullptr; }
            }
            if (is_root) {
                for (int e = 0; e < kMaxSpecK + 2; ++e) {
                    if (sample_done_ev[e]) { (void)hipEventDestroy(sample_done_ev[e]); sample_done_ev[e] = nullptr; }
                }
                std::memset(&logits_peers, 0, sizeof(logits_peers));
            }
            if (main_streams[rank])     { (void)hipStreamDestroy(main_streams[rank]);     main_streams[rank] = nullptr; }
            if (aux_streams[rank])      { (void)hipStreamDestroy(aux_streams[rank]);      aux_streams[rank] = nullptr; }
            if (dma_streams[rank])      { (void)hipStreamDestroy(dma_streams[rank]);      dma_streams[rank] = nullptr; }
            if (main_dec_streams[rank]) { (void)hipStreamDestroy(main_dec_streams[rank]); main_dec_streams[rank] = nullptr; }
            if (mhc_dec_streams[rank])  { (void)hipStreamDestroy(mhc_dec_streams[rank]);  mhc_dec_streams[rank] = nullptr; }
            if (aux_dec_streams[rank])  { (void)hipStreamDestroy(aux_dec_streams[rank]);  aux_dec_streams[rank] = nullptr; }
        });
        impl_->stop_workers();
    }

    track_a_streams_ready = false;
    impl_->initialized    = false;
}

} // namespace sybila
