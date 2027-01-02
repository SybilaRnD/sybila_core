// ============================================================================
// sybila_core (generic): Portable Pure-HIP 64-Bit Wrap-Free xGMI Collectives
//
// 100% Portable (CDNA2/3/4 Wave64 + RDNA3/4 Wave32):
//   - ZERO inline assembly, ZERO target-specific intrinsics, ZERO hardcoded Wave64.
//   - Protocol-compatible with arch/gfx90a flag slots for live A/B switching.
//   - Deterministic rank-ordered det_add() -> bit-exact across ranks & topos.
//   - Single-CTA chunked execution -> deadlock-free even on 1-GPU loopback.
// ============================================================================

#include "sybila/types.hpp"
#include "kernels/api/kernel_ops.hpp"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/math_safe.cuh"
#include "kernels/core/quant_codecs.cuh"

#include <cmath>
#include <cstdint>

namespace sybila::kernels::generic {
namespace {

using core::bf16_to_f32;
using core::block_sum_f32;
using core::f32_to_bf16_rne;
using core::kWavesPerBlock;
using core::safe_sigmoid_f32;
using core::spin_pause;
using core::system_fence;

// Flag layout inside uint64_t flags[rank][0..511] (identical to arch/gfx90a)
constexpr int     kU64GlobalSeq = 208;
constexpr int     kU64BarSeq    = 256;
constexpr int     kU64Bar0      = 272;
constexpr int     kU64Bar1      = 288;
constexpr int     kU64Bar2      = 304;
constexpr int     kU64PfFree0   = 320;
constexpr int     kU64PfFree1   = 336;
constexpr int     kU64PfFree2   = 352;
constexpr int     kU64PfData0   = 368;
constexpr int     kU64PfData1   = 384;
constexpr int     kU64PfData2   = 400;
constexpr int64_t kRingMaxToks  = 64;

__device__ __forceinline__ float det_add(float mine, float peer, bool my_rank_lt_peer) {
    return my_rank_lt_peer ? (mine + peer) : (peer + mine);
}

__device__ __forceinline__ void nt_store_f32(float* p, float v) {
    __builtin_nontemporal_store(v, p);
}
__device__ __forceinline__ float nt_load_f32(const float* p) {
    return __builtin_nontemporal_load(p);
}
__device__ __forceinline__ void nt_store_u64(uint64_t* p, uint64_t v) {
    __builtin_nontemporal_store(v, p);
}
__device__ __forceinline__ uint64_t nt_load_u64(const uint64_t* p) {
    return __builtin_nontemporal_load(p);
}
__device__ __forceinline__ void nt_store_u16(uint16_t* p, uint16_t v) {
    __builtin_nontemporal_store(v, p);
}
__device__ __forceinline__ uint16_t nt_load_u16(const uint16_t* p) {
    return __builtin_nontemporal_load(p);
}

__device__ __forceinline__ void signal_sys_u64(uint64_t* peer_flag, uint64_t val) {
    __hip_atomic_store(peer_flag, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Relaxed spin-poll (0 L2 invalidations inside spin!) + system-scope acquire fence on exit.
// 100% coherent across both UVA P2P xGMI and non-P2P host-staged (kXgmiTopoHostStaged) PCIe racks!
__device__ __forceinline__ void wait_sys_u64(const uint64_t* local_flag, uint64_t target) {
    while (__hip_atomic_load(local_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < target) {
        spin_pause();
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

template <int TP_SIZE>
__device__ __forceinline__ void cta_entry_barrier(
    uint64_t* local_flags, uint64_t* p1_flags, uint64_t* p2_flags, uint64_t* p3_flags,
    uint64_t seq
) {
    if (threadIdx.x == 0) {
        const uint64_t enter_val = seq * 2ULL - 1ULL;
        signal_sys_u64(&p1_flags[kU64PfFree0], enter_val);
        if constexpr (TP_SIZE >= 4) signal_sys_u64(&p2_flags[kU64PfFree1], enter_val);
        if constexpr (TP_SIZE >= 8) signal_sys_u64(&p3_flags[kU64PfFree2], enter_val);
        wait_sys_u64(&local_flags[kU64PfFree0], enter_val);
        if constexpr (TP_SIZE >= 4) wait_sys_u64(&local_flags[kU64PfFree1], enter_val);
        if constexpr (TP_SIZE >= 8) wait_sys_u64(&local_flags[kU64PfFree2], enter_val);
    }
    __syncthreads();
}

__device__ __forceinline__ void cta_hop_barrier(
    uint64_t* local_flags, uint64_t* peer_flags, int u64_off, uint64_t seq
) {
    system_fence();
    __syncthreads();
    if (threadIdx.x == 0) {
        signal_sys_u64(&peer_flags[u64_off], seq);
        wait_sys_u64(&local_flags[u64_off], seq);
    }
    __syncthreads();
}

template <int TP_SIZE>
__device__ __forceinline__ void cta_exit_barrier(
    uint64_t* local_flags, uint64_t* p1_flags, uint64_t* p2_flags, uint64_t* p3_flags,
    uint64_t* seq_counter_dev, uint64_t seq
) {
    system_fence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t exit_val = seq * 2ULL;
        signal_sys_u64(&p1_flags[kU64PfFree0], exit_val);
        if constexpr (TP_SIZE >= 4) signal_sys_u64(&p2_flags[kU64PfFree1], exit_val);
        if constexpr (TP_SIZE >= 8) signal_sys_u64(&p3_flags[kU64PfFree2], exit_val);
        wait_sys_u64(&local_flags[kU64PfFree0], exit_val);
        if constexpr (TP_SIZE >= 4) wait_sys_u64(&local_flags[kU64PfFree1], exit_val);
        if constexpr (TP_SIZE >= 8) wait_sys_u64(&local_flags[kU64PfFree2], exit_val);
        __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (seq_counter_dev != nullptr) {
            __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// Reusable 1-CTA Butterfly AllReduce of [0..n-1] floats into local_b0 (TP=2/4) or local_b1 (TP=8)
// Expects initial local values to have been stored in p1_b0 by caller? Better: caller fills
// local_b0 (own) or reads via callback; here we do the standard 1/2/3-hop exchange starting
// with local values already staged in local_b2? No, b2 may be nullptr for TP2/4!
// So we pass a lambda `read_local(i)` so zero extra scratch is required.
template <int TP_SIZE, typename ReadLocalFn>
__device__ __forceinline__ float* cta_butterfly_reduce_f32(
    float* local_b0, float* local_b1, float* local_b2,
    float* p1_b0,    float* p2_b1,    float* p3_b2,
    uint64_t* local_flags, uint64_t* p1_flags, uint64_t* p2_flags, uint64_t* p3_flags,
    uint32_t lt_mask, uint64_t seq, int64_t count, ReadLocalFn read_local
) {
    const int tid = int(threadIdx.x);
    const bool lt1 = (lt_mask & 1u) != 0u;
    const bool lt2 = (lt_mask & 2u) != 0u;
    const bool lt3 = (lt_mask & 4u) != 0u;

    for (int64_t i = tid; i < count; i += 256) {
        nt_store_f32(&p1_b0[i], read_local(i));
    }
    cta_hop_barrier(local_flags, p1_flags, kU64PfData0, seq);

    if constexpr (TP_SIZE == 2) {
        for (int64_t i = tid; i < count; i += 256) {
            const float v = det_add(read_local(i), nt_load_f32(&local_b0[i]), lt1);
            nt_store_f32(&local_b0[i], v);
        }
        core::device_fence();
        __syncthreads();
        return local_b0;
    } else if constexpr (TP_SIZE == 4) {
        for (int64_t i = tid; i < count; i += 256) {
            const float v = det_add(read_local(i), nt_load_f32(&local_b0[i]), lt1);
            nt_store_f32(&p2_b1[i], v);
            nt_store_f32(&local_b0[i], v);
        }
        cta_hop_barrier(local_flags, p2_flags, kU64PfData1, seq);
        for (int64_t i = tid; i < count; i += 256) {
            const float v = det_add(nt_load_f32(&local_b0[i]), nt_load_f32(&local_b1[i]), lt2);
            nt_store_f32(&local_b0[i], v);
        }
        core::device_fence();
        __syncthreads();
        return local_b0;
    } else {
        for (int64_t i = tid; i < count; i += 256) {
            const float v = det_add(read_local(i), nt_load_f32(&local_b0[i]), lt1);
            nt_store_f32(&p2_b1[i], v);
            nt_store_f32(&local_b0[i], v);
        }
        cta_hop_barrier(local_flags, p2_flags, kU64PfData1, seq);
        for (int64_t i = tid; i < count; i += 256) {
            const float v = det_add(nt_load_f32(&local_b0[i]), nt_load_f32(&local_b1[i]), lt2);
            nt_store_f32(&p3_b2[i], v);
            nt_store_f32(&local_b1[i], v);
        }
        cta_hop_barrier(local_flags, p3_flags, kU64PfData2, seq);
        for (int64_t i = tid; i < count; i += 256) {
            const float v = det_add(nt_load_f32(&local_b1[i]), nt_load_f32(&local_b2[i]), lt3);
            nt_store_f32(&local_b1[i], v);
        }
        core::device_fence();
        __syncthreads();
        return local_b1;
    }
}

static inline bool host_valid_peers(const SybilaXgmiPeers* p) {
    if (p == nullptr) return false;
    const int32_t tp = p->tp_size;
    if (tp != 2 && tp != 4 && tp != 8) return false;
    if (p->rank < 0 || p->rank >= 8 || p->peer1 < 0 || p->peer1 >= 8) return false;
    if (tp >= 4 && (p->peer2 < 0 || p->peer2 >= 8)) return false;
    if (tp >= 8 && (p->peer3 < 0 || p->peer3 >= 8)) return false;
    // Generic backend always runs system-scope coherent deterministic Butterfly
    // (safe across P2P xGMI and non-P2P kXgmiTopoHostStaged racks; never assumes FullMesh).
    (void)sybila::xgmi_topo_base_mode(p->topo_mode);
    (void)sybila::xgmi_topo_is_host_staged(p->topo_mode);
    return true;
}

static inline uint32_t host_lt_mask(const SybilaXgmiPeers* p) {
    uint32_t m = 0u;
    if (p->rank < p->peer1) m |= 1u;
    if (p->rank < p->peer2) m |= 2u;
    if (p->rank < p->peer3) m |= 4u;
    return m;
}

static inline int64_t host_ring_dim(const SybilaXgmiPeers* p) {
    return (p != nullptr && p->ring_max_dim > 0) ? int64_t(p->ring_max_dim) : 3840LL;
}

static inline int64_t host_ring_rows(const SybilaXgmiPeers* p) {
    return (p != nullptr && p->ring_max_rows > 0) ? int64_t(p->ring_max_rows) : (8LL * kRingMaxToks);
}

// ============================================================================
// 1. Standalone Hypercube Barrier
// ============================================================================
template <int TP_SIZE>
__global__ __launch_bounds__(64)
void xgmi_barrier_kernel(
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags
) {
    if (threadIdx.x != 0) return;
    const uint64_t seq =
        __hip_atomic_load(&local_flags[kU64BarSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    system_fence();
    signal_sys_u64(&p1_flags[kU64Bar0], seq);
    wait_sys_u64(&local_flags[kU64Bar0], seq);
    if constexpr (TP_SIZE >= 4) {
        signal_sys_u64(&p2_flags[kU64Bar1], seq);
        wait_sys_u64(&local_flags[kU64Bar1], seq);
    }
    if constexpr (TP_SIZE >= 8) {
        signal_sys_u64(&p3_flags[kU64Bar2], seq);
        wait_sys_u64(&local_flags[kU64Bar2], seq);
    }
    system_fence();
    __hip_atomic_store(&local_flags[kU64BarSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

// ============================================================================
// 2. General AllReduce (TP1 + TP2/4/8 chunked deterministic butterfly)
// ============================================================================
__global__ __launch_bounds__(256)
void allreduce_tp1_kernel(
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    uint16_t* __restrict__ out_bf16, int64_t total_elems
) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + int64_t(threadIdx.x); i < total_elems; i += stride) {
        float v = in_is_f32 ? static_cast<const float*>(partial_in)[i]
                            : bf16_to_f32(static_cast<const uint16_t*>(partial_in)[i]);
        if (extra_bf16 != nullptr) {
            if (!extra_before_ar) v = bf16_to_f32(f32_to_bf16_rne(v));
            v += bf16_to_f32(extra_bf16[i]);
        }
        out_bf16[i] = f32_to_bf16_rne(v);
    }
}

template <int TP_SIZE>
__global__ __launch_bounds__(256)
void xgmi_allreduce_chunk_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    uint16_t* __restrict__ out_bf16, int64_t elem_off, int64_t chunk_elems
) {
    __shared__ uint64_t s_seq;
    const int tid = int(threadIdx.x);
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq = s_seq;

    cta_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq);

    const float*    pf = static_cast<const float*>(partial_in) + elem_off;
    const uint16_t* pb = static_cast<const uint16_t*>(partial_in) + elem_off;
    const uint16_t* eb = (extra_bf16 != nullptr) ? (extra_bf16 + elem_off) : nullptr;
    uint16_t*       ob = out_bf16 + elem_off;

    float* res = cta_butterfly_reduce_f32<TP_SIZE>(
        local_b0, local_b1, local_b2, p1_b0, p2_b1, p3_b2,
        local_flags, p1_flags, p2_flags, p3_flags, lt_mask, seq, chunk_elems,
        [&](int64_t i) -> float {
            float v = in_is_f32 ? pf[i] : bf16_to_f32(pb[i]);
            if (extra_before_ar && eb != nullptr) v += bf16_to_f32(eb[i]);
            return v;
        });

    for (int64_t i = tid; i < chunk_elems; i += 256) {
        float v = nt_load_f32(&res[i]);
        if (!extra_before_ar && eb != nullptr) {
            v = bf16_to_f32(f32_to_bf16_rne(v)) + bf16_to_f32(eb[i]);
        }
        ob[i] = f32_to_bf16_rne(v);
    }

    cta_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq);
}

// ============================================================================
// 3. Self-Describing Hypercube AllGather (gather_dim=0 or 1)
// ============================================================================
__device__ __forceinline__ void ag_scatter_bf16(
    uint16_t* __restrict__ dst_bf16, int32_t rk, int32_t tp, int32_t T, int32_t C,
    int32_t gather_dim, int64_t elem_off, int64_t i, uint16_t v
) {
    if (gather_dim == 0) {
        dst_bf16[int64_t(rk) * int64_t(T) * C + elem_off + i] = v;
    } else {
        const int64_t g = elem_off + i;
        const int64_t t = g / C;
        const int64_t c = g - t * C;
        dst_bf16[(t * tp + rk) * C + c] = v;
    }
}

template <int TP_SIZE>
__global__ __launch_bounds__(256)
void xgmi_allgather_chunk_kernel(
    uint16_t* __restrict__ local_b0, uint16_t* __restrict__ local_b1, uint16_t* __restrict__ local_b2,
    uint16_t* __restrict__ p1_b0,    uint16_t* __restrict__ p2_b1,    uint16_t* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev, int32_t my_rank,
    const uint16_t* __restrict__ src_bf16, uint16_t* __restrict__ dst_bf16,
    int32_t T, int32_t C, int32_t gather_dim, int64_t elem_off, int64_t chunk_elems
) {
    constexpr int64_t kHdr = 8;
    __shared__ uint64_t s_seq;
    __shared__ uint16_t s_ids[8];
    const int tid = int(threadIdx.x);
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq = s_seq;

    cta_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq);

    const uint16_t* my_src = src_bf16 + elem_off;
    for (int64_t i = tid; i < chunk_elems; i += 256) {
        const uint16_t v = my_src[i];
        ag_scatter_bf16(dst_bf16, my_rank, TP_SIZE, T, C, gather_dim, elem_off, i, v);
        nt_store_u16(&p1_b0[kHdr + i], v);
    }
    if (tid == 0) nt_store_u16(&p1_b0[0], uint16_t(my_rank));
    cta_hop_barrier(local_flags, p1_flags, kU64PfData0, seq);

    if (tid == 0) { s_ids[0] = uint16_t(my_rank); s_ids[1] = nt_load_u16(&local_b0[0]); }
    __syncthreads();
    for (int64_t i = tid; i < chunk_elems; i += 256) {
        ag_scatter_bf16(dst_bf16, int32_t(s_ids[1]), TP_SIZE, T, C, gather_dim, elem_off, i, nt_load_u16(&local_b0[kHdr + i]));
    }

    if constexpr (TP_SIZE >= 4) {
        if (tid < 2) nt_store_u16(&p2_b1[tid], s_ids[tid]);
        for (int64_t i = tid; i < chunk_elems; i += 256) {
            nt_store_u16(&p2_b1[kHdr + i], my_src[i]);
            nt_store_u16(&p2_b1[kHdr + chunk_elems + i], nt_load_u16(&local_b0[kHdr + i]));
        }
        cta_hop_barrier(local_flags, p2_flags, kU64PfData1, seq);
        if (tid < 2) s_ids[2 + tid] = nt_load_u16(&local_b1[tid]);
        __syncthreads();
        for (int s = 0; s < 2; ++s) {
            const int32_t rk = int32_t(s_ids[2 + s]);
            for (int64_t i = tid; i < chunk_elems; i += 256) {
                ag_scatter_bf16(dst_bf16, rk, TP_SIZE, T, C, gather_dim, elem_off, i,
                                nt_load_u16(&local_b1[kHdr + int64_t(s) * chunk_elems + i]));
            }
        }
    }

    if constexpr (TP_SIZE >= 8) {
        if (tid < 4) nt_store_u16(&p3_b2[tid], s_ids[tid]);
        for (int64_t i = tid; i < chunk_elems; i += 256) {
            nt_store_u16(&p3_b2[kHdr + i], my_src[i]);
            nt_store_u16(&p3_b2[kHdr + chunk_elems + i], nt_load_u16(&local_b0[kHdr + i]));
            nt_store_u16(&p3_b2[kHdr + 2 * chunk_elems + i], nt_load_u16(&local_b1[kHdr + i]));
            nt_store_u16(&p3_b2[kHdr + 3 * chunk_elems + i], nt_load_u16(&local_b1[kHdr + chunk_elems + i]));
        }
        cta_hop_barrier(local_flags, p3_flags, kU64PfData2, seq);
        if (tid < 4) s_ids[4 + tid] = nt_load_u16(&local_b2[tid]);
        __syncthreads();
        for (int s = 0; s < 4; ++s) {
            const int32_t rk = int32_t(s_ids[4 + s]);
            for (int64_t i = tid; i < chunk_elems; i += 256) {
                ag_scatter_bf16(dst_bf16, rk, TP_SIZE, T, C, gather_dim, elem_off, i,
                                nt_load_u16(&local_b2[kHdr + int64_t(s) * chunk_elems + i]));
            }
        }
    }

    cta_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq);
}

// ============================================================================
// 4. Cross-TP Greedy Argmax Reduce (0ULL -> 0 guard + auto-reset!)
// ============================================================================
__device__ __forceinline__ int32_t unpack_argmax_id(uint64_t v) {
    return (v == 0ULL) ? 0 : static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(v & 0xFFFFFFFFULL));
}

__global__ __launch_bounds__(256)
void argmax_tp1_kernel(uint64_t* __restrict__ local_best_u64, int32_t* __restrict__ out_token_ids, int32_t num_tokens) {
    const int t = int(blockIdx.x) * blockDim.x + int(threadIdx.x);
    if (t >= num_tokens) return;
    const uint64_t v = local_best_u64[t];
    local_best_u64[t] = 0ULL;
    out_token_ids[t] = unpack_argmax_id(v);
}

template <int TP_SIZE>
__global__ __launch_bounds__(256)
void xgmi_argmax_chunk_kernel(
    uint64_t* __restrict__ local_b0, uint64_t* __restrict__ local_b1, uint64_t* __restrict__ local_b2,
    uint64_t* __restrict__ p1_b0,    uint64_t* __restrict__ p2_b1,    uint64_t* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev,
    uint64_t* __restrict__ local_best_u64, int32_t* __restrict__ out_token_ids, int32_t chunk_toks
) {
    __shared__ uint64_t s_seq;
    const int tid = int(threadIdx.x);
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq = s_seq;

    cta_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq);

    for (int t = tid; t < chunk_toks; t += 256) nt_store_u64(&p1_b0[t], local_best_u64[t]);
    cta_hop_barrier(local_flags, p1_flags, kU64PfData0, seq);

    if constexpr (TP_SIZE == 2) {
        for (int t = tid; t < chunk_toks; t += 256) {
            const uint64_t a = local_best_u64[t]; local_best_u64[t] = 0ULL;
            const uint64_t b = nt_load_u64(&local_b0[t]);
            out_token_ids[t] = unpack_argmax_id((a >= b) ? a : b);
        }
    } else {
        for (int t = tid; t < chunk_toks; t += 256) {
            const uint64_t a = local_best_u64[t]; local_best_u64[t] = 0ULL;
            const uint64_t b = nt_load_u64(&local_b0[t]);
            const uint64_t s1 = (a >= b) ? a : b;
            nt_store_u64(&p2_b1[t], s1);
            nt_store_u64(&local_b0[t], s1);
        }
        cta_hop_barrier(local_flags, p2_flags, kU64PfData1, seq);

        if constexpr (TP_SIZE == 4) {
            for (int t = tid; t < chunk_toks; t += 256) {
                const uint64_t a = nt_load_u64(&local_b0[t]);
                const uint64_t b = nt_load_u64(&local_b1[t]);
                out_token_ids[t] = unpack_argmax_id((a >= b) ? a : b);
            }
        } else {
            for (int t = tid; t < chunk_toks; t += 256) {
                const uint64_t a = nt_load_u64(&local_b0[t]);
                const uint64_t b = nt_load_u64(&local_b1[t]);
                const uint64_t s2 = (a >= b) ? a : b;
                nt_store_u64(&p3_b2[t], s2);
                nt_store_u64(&local_b1[t], s2);
            }
            cta_hop_barrier(local_flags, p3_flags, kU64PfData2, seq);
            for (int t = tid; t < chunk_toks; t += 256) {
                const uint64_t a = nt_load_u64(&local_b1[t]);
                const uint64_t b = nt_load_u64(&local_b2[t]);
                out_token_ids[t] = unpack_argmax_id((a >= b) ? a : b);
            }
        }
    }

    cta_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq);
}

// ============================================================================
// 5. Direct UVA P2P Copy BF16
// ============================================================================
__global__ __launch_bounds__(256)
void uva_p2p_copy_bf16_kernel(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + int64_t(threadIdx.x); i < n; i += stride) {
        nt_store_u16(&dst[i], src[i]);
    }
}

// ============================================================================
// 5b. Generic Fused xGMI AllReduce + Residual Add + RMSNorm (TP1/2/4/8)
// ============================================================================
template <typename GetArFn>
__device__ __forceinline__ void residual_rmsnorm_epilogue_token(
    int32_t t, int32_t H, GetArFn get_ar,
    const uint16_t* extra_bf16, int32_t extra_after_ar,
    const uint16_t* res_in_bf16, const uint16_t* norm_w_bf16,
    uint16_t* res_out_bf16, uint16_t* normed_out_bf16,
    float eps, float* s_wave
) {
    const int tid = int(threadIdx.x);
    const int64_t row_base = int64_t(t) * H;
    const bool do_norm = (norm_w_bf16 != nullptr && normed_out_bf16 != nullptr);

    float lsq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float ar = get_ar(d);
        if (extra_after_ar && extra_bf16 != nullptr) {
            ar = bf16_to_f32(f32_to_bf16_rne(ar)) + bf16_to_f32(extra_bf16[row_base + d]);
        }
        const float ar_b = bf16_to_f32(f32_to_bf16_rne(ar));
        const uint16_t rb = f32_to_bf16_rne(bf16_to_f32(res_in_bf16[row_base + d]) + ar_b);
        res_out_bf16[row_base + d] = rb;
        if (do_norm) {
            const float rf = bf16_to_f32(rb);
            lsq += rf * rf;
        }
    }
    if (do_norm) {
        const float inv_rms = rsqrtf(block_sum_f32<256>(lsq, s_wave) / float(H) + eps);
        for (int d = tid; d < H; d += 256) {
            const float rf = bf16_to_f32(res_out_bf16[row_base + d]);
            normed_out_bf16[row_base + d] = f32_to_bf16_rne((rf * inv_rms) * bf16_to_f32(norm_w_bf16[d]));
        }
    }
}

__global__ __launch_bounds__(256)
void ar_residual_rmsnorm_tp1_kernel(
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const uint16_t* res_in_bf16, const uint16_t* __restrict__ norm_w_bf16,
    uint16_t* res_out_bf16, uint16_t* __restrict__ normed_out_bf16,
    int32_t num_tokens, int32_t H, float eps
) {
    __shared__ float s_wave[kWavesPerBlock<256>];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int64_t row_base = int64_t(t) * H;
    residual_rmsnorm_epilogue_token(
        t, H,
        [&](int d) -> float {
            float v = in_is_f32 ? static_cast<const float*>(partial_in)[row_base + d]
                                : bf16_to_f32(static_cast<const uint16_t*>(partial_in)[row_base + d]);
            if (extra_before_ar && extra_bf16 != nullptr) v += bf16_to_f32(extra_bf16[row_base + d]);
            return v;
        },
        extra_bf16, (extra_before_ar == 0 && extra_bf16 != nullptr) ? 1 : 0,
        res_in_bf16, norm_w_bf16, res_out_bf16, normed_out_bf16, eps, s_wave);
}

template <int TP_SIZE>
__global__ __launch_bounds__(256)
void xgmi_ar_residual_rmsnorm_chunk_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const uint16_t* res_in_bf16, const uint16_t* __restrict__ norm_w_bf16,
    uint16_t* res_out_bf16, uint16_t* __restrict__ normed_out_bf16,
    int32_t tok_off, int32_t chunk_toks, int32_t H, float eps
) {
    __shared__ uint64_t s_seq;
    __shared__ float s_wave[kWavesPerBlock<256>];
    if (threadIdx.x == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq = s_seq;

    cta_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq);

    const int64_t elem_off = int64_t(tok_off) * H;
    const int64_t total_f  = int64_t(chunk_toks) * H;
    float* res = cta_butterfly_reduce_f32<TP_SIZE>(
        local_b0, local_b1, local_b2, p1_b0, p2_b1, p3_b2,
        local_flags, p1_flags, p2_flags, p3_flags, lt_mask, seq, total_f,
        [&](int64_t i) -> float {
            const int64_t ti = elem_off + i;
            float v = in_is_f32 ? static_cast<const float*>(partial_in)[ti]
                                : bf16_to_f32(static_cast<const uint16_t*>(partial_in)[ti]);
            if (extra_before_ar && extra_bf16 != nullptr) v += bf16_to_f32(extra_bf16[ti]);
            return v;
        });

    for (int32_t lt = 0; lt < chunk_toks; ++lt) {
        const int64_t base = int64_t(lt) * H;
        residual_rmsnorm_epilogue_token(
            tok_off + lt, H, [&](int d) -> float { return nt_load_f32(&res[base + d]); },
            extra_bf16, (extra_before_ar == 0 && extra_bf16 != nullptr) ? 1 : 0,
            res_in_bf16, norm_w_bf16, res_out_bf16, normed_out_bf16, eps, s_wave);
        __syncthreads();
    }

    cta_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq);
}

// ============================================================================
// 6. Fused xGMI AR + Optional Latent + 3-Stream WideRes / Single-Stream MTP
// ============================================================================
template <typename GetMainFn, typename GetLatFn>
__device__ __forceinline__ void wide_epilogue_token(
    int32_t t, int32_t H, int32_t L, bool has_lat,
    GetMainFn get_main, GetLatFn get_lat,
    const uint16_t* extra_bf16, int32_t extra_after_ar,
    const uint16_t* latent_norm_w, uint16_t* latent_out,
    const uint16_t* streams_in, const uint16_t* write_logit, const uint16_t* retention_logit,
    uint16_t* streams_out,
    const uint16_t* read_logit1, const uint16_t* norm_w1, uint16_t* out1,
    const uint16_t* read_logit2, const uint16_t* norm_w2, uint16_t* out2,
    float max_forget, float eps, float* s_wave
) {
    const int tid = int(threadIdx.x);
    const bool single_stream = (write_logit == nullptr && retention_logit == nullptr);
    const bool do_read1 = (norm_w1 != nullptr && out1 != nullptr && (single_stream || read_logit1 != nullptr));
    const bool do_read2 = (norm_w2 != nullptr && out2 != nullptr && (single_stream || read_logit2 != nullptr));

    float wf[3] = {0.0f, 0.0f, 0.0f}, retf[3] = {0.0f, 0.0f, 0.0f};
    float rf1[3] = {0.0f, 0.0f, 0.0f}, rf2[3] = {0.0f, 0.0f, 0.0f};
    if (!single_stream) {
        for (int s = 0; s < 3; ++s) {
            wf[s]   = 2.0f * safe_sigmoid_f32(bf16_to_f32(write_logit[s]));
            retf[s] = fmaf(-max_forget, safe_sigmoid_f32(-bf16_to_f32(retention_logit[s])), 1.0f);
            if (do_read1) rf1[s] = bf16_to_f32(f32_to_bf16_rne(safe_sigmoid_f32(bf16_to_f32(read_logit1[s]))));
            if (do_read2) rf2[s] = bf16_to_f32(f32_to_bf16_rne(safe_sigmoid_f32(bf16_to_f32(read_logit2[s]))));
        }
    }

    float sq1 = 0.0f, sq2 = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float u = get_main(d);
        if (extra_after_ar && extra_bf16 != nullptr) {
            u = bf16_to_f32(f32_to_bf16_rne(u)) + bf16_to_f32(extra_bf16[int64_t(t) * H + d]);
        }
        if (single_stream) {
            const int64_t idx = int64_t(t) * H + d;
            const uint16_t packed = f32_to_bf16_rne(bf16_to_f32(streams_in[idx]) + u);
            streams_out[idx] = packed;
            const float rb = bf16_to_f32(packed);
            if (do_read1) { out1[idx] = packed; sq1 += rb * rb; }
            if (do_read2) { out2[idx] = packed; sq2 += rb * rb; }
        } else {
            const int64_t sbase = int64_t(t) * 3LL * H + d;
            float ns[3];
            for (int s = 0; s < 3; ++s) {
                const float sv = bf16_to_f32(streams_in[sbase + int64_t(s) * H]);
                const uint16_t packed = f32_to_bf16_rne(fmaf(u, wf[s], sv * retf[s]));
                streams_out[sbase + int64_t(s) * H] = packed;
                ns[s] = bf16_to_f32(packed);
            }
            const int64_t idx = int64_t(t) * H + d;
            if (do_read1) {
                const uint16_t xb = f32_to_bf16_rne(fmaf(rf1[2], ns[2], fmaf(rf1[1], ns[1], rf1[0] * ns[0])));
                out1[idx] = xb;
                const float xf = bf16_to_f32(xb);
                sq1 += xf * xf;
            }
            if (do_read2) {
                const uint16_t xb = f32_to_bf16_rne(fmaf(rf2[2], ns[2], fmaf(rf2[1], ns[1], rf2[0] * ns[0])));
                out2[idx] = xb;
                const float xf = bf16_to_f32(xb);
                sq2 += xf * xf;
            }
        }
    }

    if (do_read1) {
        const float inv1 = rsqrtf(block_sum_f32<256>(sq1, s_wave) / float(H) + eps);
        for (int d = tid; d < H; d += 256) {
            const int64_t idx = int64_t(t) * H + d;
            out1[idx] = f32_to_bf16_rne((bf16_to_f32(out1[idx]) * inv1) * bf16_to_f32(norm_w1[d]));
        }
    }
    if (do_read2) {
        const float inv2 = rsqrtf(block_sum_f32<256>(sq2, s_wave) / float(H) + eps);
        for (int d = tid; d < H; d += 256) {
            const int64_t idx = int64_t(t) * H + d;
            out2[idx] = f32_to_bf16_rne((bf16_to_f32(out2[idx]) * inv2) * bf16_to_f32(norm_w2[d]));
        }
    }
    if (has_lat && latent_out != nullptr) {
        float lsq = 0.0f;
        for (int d = tid; d < L; d += 256) {
            const uint16_t zb = f32_to_bf16_rne(get_lat(d));
            latent_out[int64_t(t) * L + d] = zb;
            const float zf = bf16_to_f32(zb);
            lsq += zf * zf;
        }
        if (latent_norm_w != nullptr) {
            const float inv_l = rsqrtf(block_sum_f32<256>(lsq, s_wave) / float(L) + eps);
            for (int d = tid; d < L; d += 256) {
                const int64_t idx = int64_t(t) * L + d;
                latent_out[idx] = f32_to_bf16_rne((bf16_to_f32(latent_out[idx]) * inv_l) * bf16_to_f32(latent_norm_w[d]));
            }
        }
    }
}

__global__ __launch_bounds__(256)
void wide_tp1_kernel(
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const float* __restrict__ latent_partial_f32, const uint16_t* __restrict__ latent_norm_w,
    uint16_t* __restrict__ latent_out,
    const uint16_t* __restrict__ streams_in, const uint16_t* __restrict__ write_logit,
    const uint16_t* __restrict__ retention_logit, uint16_t* __restrict__ streams_out,
    const uint16_t* __restrict__ read_logit1, const uint16_t* __restrict__ norm_w1, uint16_t* __restrict__ out1,
    const uint16_t* __restrict__ read_logit2, const uint16_t* __restrict__ norm_w2, uint16_t* __restrict__ out2,
    int32_t num_tokens, int32_t H, int32_t L, float max_forget, float eps
) {
    __shared__ float s_wave[kWavesPerBlock<256>];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const bool has_lat = (latent_partial_f32 != nullptr && L > 0);
    const float*    pf = static_cast<const float*>(partial_in) + int64_t(t) * H;
    const uint16_t* pb = static_cast<const uint16_t*>(partial_in) + int64_t(t) * H;
    wide_epilogue_token(
        t, H, L, has_lat,
        [&](int d) -> float {
            float v = in_is_f32 ? pf[d] : bf16_to_f32(pb[d]);
            if (extra_before_ar && extra_bf16 != nullptr) v += bf16_to_f32(extra_bf16[int64_t(t) * H + d]);
            return v;
        },
        [&](int d) -> float { return latent_partial_f32[int64_t(t) * L + d]; },
        extra_bf16, (extra_before_ar == 0 && extra_bf16 != nullptr) ? 1 : 0,
        latent_norm_w, latent_out, streams_in, write_logit, retention_logit, streams_out,
        read_logit1, norm_w1, out1, read_logit2, norm_w2, out2, max_forget, eps, s_wave);
}

template <int TP_SIZE>
__global__ __launch_bounds__(256)
void xgmi_ar_wide_chunk_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const float* __restrict__ latent_partial_f32, const uint16_t* __restrict__ latent_norm_w,
    uint16_t* __restrict__ latent_out,
    const uint16_t* __restrict__ streams_in, const uint16_t* __restrict__ write_logit,
    const uint16_t* __restrict__ retention_logit, uint16_t* __restrict__ streams_out,
    const uint16_t* __restrict__ read_logit1, const uint16_t* __restrict__ norm_w1, uint16_t* __restrict__ out1,
    const uint16_t* __restrict__ read_logit2, const uint16_t* __restrict__ norm_w2, uint16_t* __restrict__ out2,
    int32_t tok_off, int32_t chunk_toks, int32_t H, int32_t L, float max_forget, float eps
) {
    __shared__ uint64_t s_seq;
    __shared__ float s_wave[kWavesPerBlock<256>];
    if (threadIdx.x == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq = s_seq;

    cta_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq);

    const bool has_lat = (latent_partial_f32 != nullptr && L > 0);
    const int64_t stride_f = int64_t(H) + (has_lat ? int64_t(L) : 0LL);
    const int64_t total_f  = int64_t(chunk_toks) * stride_f;

    float* res = cta_butterfly_reduce_f32<TP_SIZE>(
        local_b0, local_b1, local_b2, p1_b0, p2_b1, p3_b2,
        local_flags, p1_flags, p2_flags, p3_flags, lt_mask, seq, total_f,
        [&](int64_t idx) -> float {
            const int32_t lt = int32_t(idx / stride_f);
            const int32_t d  = int32_t(idx - int64_t(lt) * stride_f);
            const int32_t t  = tok_off + lt;
            if (d < H) {
                const int64_t ti = int64_t(t) * H + d;
                float v = in_is_f32 ? static_cast<const float*>(partial_in)[ti]
                                    : bf16_to_f32(static_cast<const uint16_t*>(partial_in)[ti]);
                if (extra_before_ar && extra_bf16 != nullptr) v += bf16_to_f32(extra_bf16[ti]);
                return v;
            }
            return latent_partial_f32[int64_t(t) * L + (d - H)];
        });

    for (int32_t lt = 0; lt < chunk_toks; ++lt) {
        const int32_t t = tok_off + lt;
        const int64_t base = int64_t(lt) * stride_f;
        wide_epilogue_token(
            t, H, L, has_lat,
            [&](int d) -> float { return nt_load_f32(&res[base + d]); },
            [&](int d) -> float { return nt_load_f32(&res[base + H + d]); },
            extra_bf16, (extra_before_ar == 0 && extra_bf16 != nullptr) ? 1 : 0,
            latent_norm_w, latent_out, streams_in, write_logit, retention_logit, streams_out,
            read_logit1, norm_w1, out1, read_logit2, norm_w2, out2, max_forget, eps, s_wave);
        __syncthreads();
    }

    cta_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq);
}

// ============================================================================
// 7. Fused xGMI AR + 4-Stream Qwen4 HC Inject + Gemma RMSNorm
// ============================================================================
template <typename GetYFn>
__device__ __forceinline__ void hc_epilogue_token(
    int32_t t, int32_t H, GetYFn get_y,
    uint16_t* y_out, const uint16_t* h_in, const float* inj_w,
    uint16_t* h_out, const uint16_t* next_hc_norm_w, uint16_t* h_norm_out,
    float eps, float* s_wave
) {
    const int tid = int(threadIdx.x);
    const bool do_hc   = (h_in != nullptr && h_out != nullptr && inj_w != nullptr);
    const bool do_norm = do_hc && (h_norm_out != nullptr && next_hc_norm_w != nullptr);

    if (y_out != nullptr) {
        const int64_t base = int64_t(t) * H;
        for (int d = tid; d < H; d += 256) y_out[base + d] = f32_to_bf16_rne(get_y(d));
    }
    if (do_hc) {
        const float* iw = inj_w + int64_t(t) * 4;
        for (int s = 0; s < 4; ++s) {
            const float wi = iw[s];
            const int64_t hb = (int64_t(t) * 4 + s) * H;
            float sq = 0.0f;
            for (int d = tid; d < H; d += 256) {
                const uint16_t hnb = f32_to_bf16_rne(fmaf(get_y(d), wi, bf16_to_f32(h_in[hb + d])));
                h_out[hb + d] = hnb;
                if (do_norm) { const float xb = bf16_to_f32(hnb); sq += xb * xb; }
            }
            if (do_norm) {
                const float inv_rms = rsqrtf(block_sum_f32<256>(sq, s_wave) / float(H) + eps);
                for (int d = tid; d < H; d += 256) {
                    const float xb = bf16_to_f32(h_out[hb + d]);
                    const float nw = bf16_to_f32(next_hc_norm_w[int64_t(s) * H + d]);
                    h_norm_out[hb + d] = f32_to_bf16_rne((xb * inv_rms) * (1.0f + nw));
                }
            }
        }
    }
}

__global__ __launch_bounds__(256)
void hc_tp1_kernel(
    const void* __restrict__ partial_in, int32_t in_is_f32, const uint16_t* __restrict__ shared_in,
    uint16_t* __restrict__ y_out, const uint16_t* __restrict__ h_in, const float* __restrict__ inj_w,
    uint16_t* __restrict__ h_out, const uint16_t* __restrict__ next_hc_norm_w,
    uint16_t* __restrict__ h_norm_out, int32_t num_tokens, int32_t H, float eps
) {
    __shared__ float s_wave[kWavesPerBlock<256>];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int64_t base = int64_t(t) * H;
    hc_epilogue_token(
        t, H,
        [&](int d) -> float {
            float y = in_is_f32 ? static_cast<const float*>(partial_in)[base + d]
                                : bf16_to_f32(static_cast<const uint16_t*>(partial_in)[base + d]);
            if (shared_in != nullptr) y += bf16_to_f32(shared_in[base + d]);
            return y;
        },
        y_out, h_in, inj_w, h_out, next_hc_norm_w, h_norm_out, eps, s_wave);
}

template <int TP_SIZE>
__global__ __launch_bounds__(256)
void xgmi_ar_hc_chunk_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask,
    const void* __restrict__ partial_in, int32_t in_is_f32, const uint16_t* __restrict__ shared_in,
    uint16_t* __restrict__ y_out, const uint16_t* __restrict__ h_in, const float* __restrict__ inj_w,
    uint16_t* __restrict__ h_out, const uint16_t* __restrict__ next_hc_norm_w,
    uint16_t* __restrict__ h_norm_out, int32_t tok_off, int32_t chunk_toks, int32_t H, float eps
) {
    __shared__ uint64_t s_seq;
    __shared__ float s_wave[kWavesPerBlock<256>];
    if (threadIdx.x == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq = s_seq;

    cta_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq);

    const int64_t elem_off = int64_t(tok_off) * H;
    const int64_t total_f  = int64_t(chunk_toks) * H;
    float* res = cta_butterfly_reduce_f32<TP_SIZE>(
        local_b0, local_b1, local_b2, p1_b0, p2_b1, p3_b2,
        local_flags, p1_flags, p2_flags, p3_flags, lt_mask, seq, total_f,
        [&](int64_t i) -> float {
            const int64_t ti = elem_off + i;
            float v = in_is_f32 ? static_cast<const float*>(partial_in)[ti]
                                : bf16_to_f32(static_cast<const uint16_t*>(partial_in)[ti]);
            if (shared_in != nullptr) v += bf16_to_f32(shared_in[ti]);
            return v;
        });

    for (int32_t lt = 0; lt < chunk_toks; ++lt) {
        const int64_t base = int64_t(lt) * H;
        hc_epilogue_token(
            tok_off + lt, H, [&](int d) -> float { return nt_load_f32(&res[base + d]); },
            y_out, h_in, inj_w, h_out, next_hc_norm_w, h_norm_out, eps, s_wave);
        __syncthreads();
    }

    cta_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq);
}

// ============================================================================
// 8. Fused xGMI AR + 4-Stream DSV4.1 mHC Post + Collapse + RMSNorm + Aux Mean
// ============================================================================
template <typename GetXFn>
__device__ __forceinline__ void mhc_epilogue_token(
    int32_t t, int32_t H, GetXFn get_x,
    const uint16_t* res_in_4h, const float* post_mix, const float* comb_mix,
    const float* pre_mix, const uint16_t* norm_w,
    uint16_t* res_out_4h, uint16_t* out_normed, uint16_t* aux_staging,
    int32_t aux_slot, float eps, float* s_wave
) {
    const int tid = int(threadIdx.x);
    const float* pm = post_mix + int64_t(t) * 4;
    const float* cm = comb_mix + int64_t(t) * 16;
    const bool do_norm = (pre_mix != nullptr && norm_w != nullptr && out_normed != nullptr);
    const bool do_aux  = (aux_staging != nullptr && aux_slot >= 0 && aux_slot < 3);
    const float* pr = do_norm ? (pre_mix + int64_t(t) * 4) : nullptr;

    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float xt = bf16_to_f32(f32_to_bf16_rne(get_x(d)));
        const int64_t rb = int64_t(t) * 4LL * H + d;
        const float f0 = bf16_to_f32(res_in_4h[rb + 0 * H]);
        const float f1 = bf16_to_f32(res_in_4h[rb + 1 * H]);
        const float f2 = bf16_to_f32(res_in_4h[rb + 2 * H]);
        const float f3 = bf16_to_f32(res_in_4h[rb + 3 * H]);

        const uint16_t b0 = f32_to_bf16_rne(pm[0] * xt + cm[0] * f0 + cm[4] * f1 + cm[8]  * f2 + cm[12] * f3);
        const uint16_t b1 = f32_to_bf16_rne(pm[1] * xt + cm[1] * f0 + cm[5] * f1 + cm[9]  * f2 + cm[13] * f3);
        const uint16_t b2 = f32_to_bf16_rne(pm[2] * xt + cm[2] * f0 + cm[6] * f1 + cm[10] * f2 + cm[14] * f3);
        const uint16_t b3 = f32_to_bf16_rne(pm[3] * xt + cm[3] * f0 + cm[7] * f1 + cm[11] * f2 + cm[15] * f3);
        res_out_4h[rb + 0 * H] = b0; res_out_4h[rb + 1 * H] = b1;
        res_out_4h[rb + 2 * H] = b2; res_out_4h[rb + 3 * H] = b3;

        const float fb0 = bf16_to_f32(b0), fb1 = bf16_to_f32(b1);
        const float fb2 = bf16_to_f32(b2), fb3 = bf16_to_f32(b3);
        if (do_aux) {
            aux_staging[(int64_t(t) * 3 + aux_slot) * H + d] = f32_to_bf16_rne(0.25f * (fb0 + fb1 + fb2 + fb3));
        }
        if (do_norm) {
            const uint16_t cb = f32_to_bf16_rne(pr[0] * fb0 + pr[1] * fb1 + pr[2] * fb2 + pr[3] * fb3);
            out_normed[int64_t(t) * H + d] = cb;
            const float cf = bf16_to_f32(cb);
            sq += cf * cf;
        }
    }
    if (do_norm) {
        const float rstd = rsqrtf(block_sum_f32<256>(sq, s_wave) / float(H) + eps);
        for (int d = tid; d < H; d += 256) {
            const int64_t idx = int64_t(t) * H + d;
            out_normed[idx] = f32_to_bf16_rne((bf16_to_f32(out_normed[idx]) * rstd) * bf16_to_f32(norm_w[d]));
        }
    }
}

__global__ __launch_bounds__(256)
void mhc_tp1_kernel(
    const void* __restrict__ partial_in, int32_t in_is_f32, const uint16_t* __restrict__ extra_in,
    const uint16_t* __restrict__ res_in_4h, const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix, const float* __restrict__ pre_mix,
    const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ res_out_4h,
    uint16_t* __restrict__ out_normed, uint16_t* __restrict__ aux_staging,
    int32_t aux_slot, int32_t num_tokens, int32_t H, float eps
) {
    __shared__ float s_wave[kWavesPerBlock<256>];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int64_t base = int64_t(t) * H;
    mhc_epilogue_token(
        t, H,
        [&](int d) -> float {
            float x = in_is_f32 ? static_cast<const float*>(partial_in)[base + d]
                                : bf16_to_f32(static_cast<const uint16_t*>(partial_in)[base + d]);
            if (extra_in != nullptr) x += bf16_to_f32(extra_in[base + d]);
            return x;
        },
        res_in_4h, post_mix, comb_mix, pre_mix, norm_w, res_out_4h, out_normed, aux_staging, aux_slot, eps, s_wave);
}

template <int TP_SIZE>
__global__ __launch_bounds__(256)
void xgmi_ar_mhc_chunk_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask,
    const void* __restrict__ partial_in, int32_t in_is_f32, const uint16_t* __restrict__ extra_in,
    const uint16_t* __restrict__ res_in_4h, const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix, const float* __restrict__ pre_mix,
    const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ res_out_4h,
    uint16_t* __restrict__ out_normed, uint16_t* __restrict__ aux_staging,
    int32_t aux_slot, int32_t tok_off, int32_t chunk_toks, int32_t H, float eps
) {
    __shared__ uint64_t s_seq;
    __shared__ float s_wave[kWavesPerBlock<256>];
    if (threadIdx.x == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq = s_seq;

    cta_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq);

    const int64_t elem_off = int64_t(tok_off) * H;
    const int64_t total_f  = int64_t(chunk_toks) * H;
    float* res = cta_butterfly_reduce_f32<TP_SIZE>(
        local_b0, local_b1, local_b2, p1_b0, p2_b1, p3_b2,
        local_flags, p1_flags, p2_flags, p3_flags, lt_mask, seq, total_f,
        [&](int64_t i) -> float {
            const int64_t ti = elem_off + i;
            float v = in_is_f32 ? static_cast<const float*>(partial_in)[ti]
                                : bf16_to_f32(static_cast<const uint16_t*>(partial_in)[ti]);
            if (extra_in != nullptr) v += bf16_to_f32(extra_in[ti]);
            return v;
        });

    for (int32_t lt = 0; lt < chunk_toks; ++lt) {
        const int64_t base = int64_t(lt) * H;
        mhc_epilogue_token(
            tok_off + lt, H, [&](int d) -> float { return nt_load_f32(&res[base + d]); },
            res_in_4h, post_mix, comb_mix, pre_mix, norm_w, res_out_4h, out_normed, aux_staging, aux_slot, eps, s_wave);
        __syncthreads();
    }

    cta_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq);
}

} // namespace

// ============================================================================
// Public Generic Entry Points (8 ops)
// ============================================================================

void sybila_xgmi_barrier(const SybilaXgmiPeers* peers, hipStream_t stream) {
    if (!host_valid_peers(peers)) return;
    const int32_t tp = peers->tp_size, r = peers->rank, p1 = peers->peer1;
    const int32_t p2 = (tp >= 4) ? peers->peer2 : r;
    const int32_t p3 = (tp >= 8) ? peers->peer3 : r;
    if (tp == 2)      xgmi_barrier_kernel<2><<<1, 64, 0, stream>>>(peers->flags[r], peers->flags[p1], peers->flags[p2], peers->flags[p3]);
    else if (tp == 4) xgmi_barrier_kernel<4><<<1, 64, 0, stream>>>(peers->flags[r], peers->flags[p1], peers->flags[p2], peers->flags[p3]);
    else              xgmi_barrier_kernel<8><<<1, 64, 0, stream>>>(peers->flags[r], peers->flags[p1], peers->flags[p2], peers->flags[p3]);
}

void sybila_xgmi_allreduce(
    const SybilaXgmiPeers* peers,
    const void* partial_in, int32_t in_is_f32,
    const void* extra_bf16, int32_t extra_before_ar,
    void* out_bf16, int32_t num_tokens, int32_t dim,
    uint64_t* seq_counter_dev, hipStream_t stream
) {
    if (num_tokens <= 0 || dim <= 0 || partial_in == nullptr || out_bf16 == nullptr) return;
    const int32_t tp = (peers != nullptr) ? peers->tp_size : 1;
    const int64_t total_elems = int64_t(num_tokens) * dim;
    if (tp <= 1) {
        int64_t blocks = (total_elems + 255) / 256;
        if (blocks > 65535) blocks = 65535;
        allreduce_tp1_kernel<<<dim3(static_cast<unsigned>(blocks)), 256, 0, stream>>>(
            partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar,
            static_cast<uint16_t*>(out_bf16), total_elems);
        return;
    }
    if (!host_valid_peers(peers)) return;
    const int32_t r = peers->rank, p1 = peers->peer1;
    const int32_t p2 = (tp >= 4) ? peers->peer2 : r;
    const int32_t p3 = (tp >= 8) ? peers->peer3 : r;
    const uint32_t lt = host_lt_mask(peers);
    const int64_t max_chunk = host_ring_rows(peers) * host_ring_dim(peers);
    if (max_chunk <= 0) return;

    float* lb0 = static_cast<float*>(peers->b0[r]);  float* lb1 = static_cast<float*>(peers->b1[r]);  float* lb2 = static_cast<float*>(peers->b2[r]);
    float* pb0 = static_cast<float*>(peers->b0[p1]); float* pb1 = static_cast<float*>(peers->b1[p2]); float* pb2 = static_cast<float*>(peers->b2[p3]);
    uint64_t* lfl = peers->flags[r], *p1fl = peers->flags[p1], *p2fl = peers->flags[p2], *p3fl = peers->flags[p3];

    for (int64_t off = 0; off < total_elems; off += max_chunk) {
        const int64_t chunk = (total_elems - off < max_chunk) ? (total_elems - off) : max_chunk;
        if (tp == 2)      xgmi_allreduce_chunk_kernel<2><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<uint16_t*>(out_bf16), off, chunk);
        else if (tp == 4) xgmi_allreduce_chunk_kernel<4><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<uint16_t*>(out_bf16), off, chunk);
        else              xgmi_allreduce_chunk_kernel<8><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<uint16_t*>(out_bf16), off, chunk);
    }
}

void sybila_xgmi_allgather(
    const SybilaXgmiPeers* peers,
    const void* src_bf16, void* dst_bf16,
    int32_t num_tokens, int32_t cols_per_rank, int32_t gather_dim,
    uint64_t* seq_counter_dev, hipStream_t stream
) {
    if (num_tokens <= 0 || cols_per_rank <= 0 || src_bf16 == nullptr || dst_bf16 == nullptr) return;
    const int32_t tp = (peers != nullptr) ? peers->tp_size : 1;
    const int64_t total_elems = int64_t(num_tokens) * cols_per_rank;
    if (tp <= 1) {
        if (src_bf16 != dst_bf16) generic::sybila_uva_p2p_copy_bf16(src_bf16, dst_bf16, total_elems, stream);
        return;
    }
    if (!host_valid_peers(peers)) return;
    const int32_t r = peers->rank, p1 = peers->peer1;
    const int32_t p2 = (tp >= 4) ? peers->peer2 : r;
    const int32_t p3 = (tp >= 8) ? peers->peer3 : r;
    const int64_t max_chunk = (host_ring_rows(peers) * host_ring_dim(peers)) / 2LL - 8LL;
    if (max_chunk <= 0) return;

    uint16_t* lb0 = static_cast<uint16_t*>(peers->b0[r]);  uint16_t* lb1 = static_cast<uint16_t*>(peers->b1[r]);  uint16_t* lb2 = static_cast<uint16_t*>(peers->b2[r]);
    uint16_t* pb0 = static_cast<uint16_t*>(peers->b0[p1]); uint16_t* pb1 = static_cast<uint16_t*>(peers->b1[p2]); uint16_t* pb2 = static_cast<uint16_t*>(peers->b2[p3]);
    uint64_t* lfl = peers->flags[r], *p1fl = peers->flags[p1], *p2fl = peers->flags[p2], *p3fl = peers->flags[p3];

    for (int64_t off = 0; off < total_elems; off += max_chunk) {
        const int64_t chunk = (total_elems - off < max_chunk) ? (total_elems - off) : max_chunk;
        if (tp == 2)      xgmi_allgather_chunk_kernel<2><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, r, static_cast<const uint16_t*>(src_bf16), static_cast<uint16_t*>(dst_bf16), num_tokens, cols_per_rank, gather_dim, off, chunk);
        else if (tp == 4) xgmi_allgather_chunk_kernel<4><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, r, static_cast<const uint16_t*>(src_bf16), static_cast<uint16_t*>(dst_bf16), num_tokens, cols_per_rank, gather_dim, off, chunk);
        else              xgmi_allgather_chunk_kernel<8><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, r, static_cast<const uint16_t*>(src_bf16), static_cast<uint16_t*>(dst_bf16), num_tokens, cols_per_rank, gather_dim, off, chunk);
    }
}

void sybila_xgmi_argmax_reduce(
    const SybilaXgmiPeers* peers,
    uint64_t* local_best_u64, int32_t* out_token_ids,
    int32_t num_tokens, uint64_t* seq_counter_dev, hipStream_t stream
) {
    if (num_tokens <= 0 || local_best_u64 == nullptr || out_token_ids == nullptr) return;
    const int32_t tp = (peers != nullptr) ? peers->tp_size : 1;
    if (tp <= 1) {
        argmax_tp1_kernel<<<dim3(static_cast<unsigned>((num_tokens + 255) / 256)), 256, 0, stream>>>(
            local_best_u64, out_token_ids, num_tokens);
        return;
    }
    if (!host_valid_peers(peers)) return;
    const int32_t r = peers->rank, p1 = peers->peer1;
    const int32_t p2 = (tp >= 4) ? peers->peer2 : r;
    const int32_t p3 = (tp >= 8) ? peers->peer3 : r;
    const int64_t max_toks = (host_ring_rows(peers) * host_ring_dim(peers)) / 2LL;
    if (max_toks <= 0) return;

    uint64_t* lb0 = static_cast<uint64_t*>(peers->b0[r]);  uint64_t* lb1 = static_cast<uint64_t*>(peers->b1[r]);  uint64_t* lb2 = static_cast<uint64_t*>(peers->b2[r]);
    uint64_t* pb0 = static_cast<uint64_t*>(peers->b0[p1]); uint64_t* pb1 = static_cast<uint64_t*>(peers->b1[p2]); uint64_t* pb2 = static_cast<uint64_t*>(peers->b2[p3]);
    uint64_t* lfl = peers->flags[r], *p1fl = peers->flags[p1], *p2fl = peers->flags[p2], *p3fl = peers->flags[p3];

    const int32_t step = (max_toks > 0x7FFFFFFFLL) ? 0x7FFFFFFF : int32_t(max_toks);
    for (int32_t off = 0; off < num_tokens; off += step) {
        const int32_t chunk = (num_tokens - off < step) ? (num_tokens - off) : step;
        if (tp == 2)      xgmi_argmax_chunk_kernel<2><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, local_best_u64 + off, out_token_ids + off, chunk);
        else if (tp == 4) xgmi_argmax_chunk_kernel<4><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, local_best_u64 + off, out_token_ids + off, chunk);
        else              xgmi_argmax_chunk_kernel<8><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, local_best_u64 + off, out_token_ids + off, chunk);
    }
}

void sybila_uva_p2p_copy_bf16(const void* src_bf16, void* dst_peer_bf16, int64_t num_elems, hipStream_t stream) {
    if (num_elems <= 0 || src_bf16 == nullptr || dst_peer_bf16 == nullptr) return;
    int64_t blocks = (num_elems + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    uva_p2p_copy_bf16_kernel<<<dim3(static_cast<unsigned>(blocks)), 256, 0, stream>>>(
        static_cast<const uint16_t*>(src_bf16), static_cast<uint16_t*>(dst_peer_bf16), num_elems);
}

void sybila_xgmi_ar_residual_rmsnorm(
    const SybilaXgmiPeers* peers,
    const void* partial_in, int32_t in_is_f32,
    const void* extra_bf16, int32_t extra_before_ar,
    const void* res_in_bf16, const void* norm_w_bf16,
    void* res_out_bf16, void* normed_out_bf16,
    int32_t num_tokens, int32_t hidden_size, float eps,
    uint64_t* seq_counter_dev, hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || partial_in == nullptr ||
        res_in_bf16 == nullptr || res_out_bf16 == nullptr) return;
    const int32_t tp = (peers != nullptr) ? peers->tp_size : 1;
    if (tp <= 1) {
        ar_residual_rmsnorm_tp1_kernel<<<dim3(static_cast<unsigned>(num_tokens)), 256, 0, stream>>>(
            partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar,
            static_cast<const uint16_t*>(res_in_bf16), static_cast<const uint16_t*>(norm_w_bf16),
            static_cast<uint16_t*>(res_out_bf16), static_cast<uint16_t*>(normed_out_bf16),
            num_tokens, hidden_size, eps);
        return;
    }
    if (!host_valid_peers(peers)) return;
    const int32_t r = peers->rank, p1 = peers->peer1;
    const int32_t p2 = (tp >= 4) ? peers->peer2 : r;
    const int32_t p3 = (tp >= 8) ? peers->peer3 : r;
    const uint32_t lt = host_lt_mask(peers);
    const int64_t max_toks = (host_ring_rows(peers) * host_ring_dim(peers)) / int64_t(hidden_size);
    if (max_toks <= 0) return;

    float* lb0 = static_cast<float*>(peers->b0[r]);  float* lb1 = static_cast<float*>(peers->b1[r]);  float* lb2 = static_cast<float*>(peers->b2[r]);
    float* pb0 = static_cast<float*>(peers->b0[p1]); float* pb1 = static_cast<float*>(peers->b1[p2]); float* pb2 = static_cast<float*>(peers->b2[p3]);
    uint64_t* lfl = peers->flags[r], *p1fl = peers->flags[p1], *p2fl = peers->flags[p2], *p3fl = peers->flags[p3];

    const int32_t step = (max_toks > 0x7FFFFFFFLL) ? 0x7FFFFFFF : int32_t(max_toks);
    for (int32_t off = 0; off < num_tokens; off += step) {
        const int32_t chunk = (num_tokens - off < step) ? (num_tokens - off) : step;
        if (tp == 2)      xgmi_ar_residual_rmsnorm_chunk_kernel<2><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<const uint16_t*>(res_in_bf16), static_cast<const uint16_t*>(norm_w_bf16), static_cast<uint16_t*>(res_out_bf16), static_cast<uint16_t*>(normed_out_bf16), off, chunk, hidden_size, eps);
        else if (tp == 4) xgmi_ar_residual_rmsnorm_chunk_kernel<4><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<const uint16_t*>(res_in_bf16), static_cast<const uint16_t*>(norm_w_bf16), static_cast<uint16_t*>(res_out_bf16), static_cast<uint16_t*>(normed_out_bf16), off, chunk, hidden_size, eps);
        else              xgmi_ar_residual_rmsnorm_chunk_kernel<8><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<const uint16_t*>(res_in_bf16), static_cast<const uint16_t*>(norm_w_bf16), static_cast<uint16_t*>(res_out_bf16), static_cast<uint16_t*>(normed_out_bf16), off, chunk, hidden_size, eps);
    }
}

void sybila_xgmi_ar_wide_write_read_norm(
    const SybilaXgmiPeers* peers,
    const void* partial_in, int32_t in_is_f32,
    const void* extra_update_bf16, int32_t extra_before_ar,
    const float* latent_partial_f32, const void* latent_norm_w_bf16, void* latent_norm_out_bf16,
    const void* streams_in_bf16, const void* write_logit_bf16, const void* retention_logit_bf16,
    void* streams_out_bf16,
    const void* next_read_logit1, const void* next_norm_w1, void* next_out1_bf16,
    const void* next_read_logit2, const void* next_norm_w2, void* next_out2_bf16,
    int32_t num_tokens, int32_t hidden_size, int32_t latent_dim,
    float max_forget, float eps, uint64_t* seq_counter_dev, hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || partial_in == nullptr || streams_in_bf16 == nullptr || streams_out_bf16 == nullptr) return;
    const int32_t tp = (peers != nullptr) ? peers->tp_size : 1;
    if (tp <= 1) {
        wide_tp1_kernel<<<dim3(static_cast<unsigned>(num_tokens)), 256, 0, stream>>>(
            partial_in, in_is_f32, static_cast<const uint16_t*>(extra_update_bf16), extra_before_ar,
            latent_partial_f32, static_cast<const uint16_t*>(latent_norm_w_bf16), static_cast<uint16_t*>(latent_norm_out_bf16),
            static_cast<const uint16_t*>(streams_in_bf16), static_cast<const uint16_t*>(write_logit_bf16),
            static_cast<const uint16_t*>(retention_logit_bf16), static_cast<uint16_t*>(streams_out_bf16),
            static_cast<const uint16_t*>(next_read_logit1), static_cast<const uint16_t*>(next_norm_w1), static_cast<uint16_t*>(next_out1_bf16),
            static_cast<const uint16_t*>(next_read_logit2), static_cast<const uint16_t*>(next_norm_w2), static_cast<uint16_t*>(next_out2_bf16),
            num_tokens, hidden_size, latent_dim, max_forget, eps);
        return;
    }
    if (!host_valid_peers(peers)) return;
    const int32_t r = peers->rank, p1 = peers->peer1;
    const int32_t p2 = (tp >= 4) ? peers->peer2 : r;
    const int32_t p3 = (tp >= 8) ? peers->peer3 : r;
    const uint32_t lt = host_lt_mask(peers);
    const bool has_lat = (latent_partial_f32 != nullptr && latent_dim > 0);
    const int64_t need_dim = int64_t(hidden_size) + (has_lat ? int64_t(latent_dim) : 0LL);
    const int64_t max_toks = (host_ring_rows(peers) * host_ring_dim(peers)) / need_dim;
    if (max_toks <= 0) return;

    float* lb0 = static_cast<float*>(peers->b0[r]);  float* lb1 = static_cast<float*>(peers->b1[r]);  float* lb2 = static_cast<float*>(peers->b2[r]);
    float* pb0 = static_cast<float*>(peers->b0[p1]); float* pb1 = static_cast<float*>(peers->b1[p2]); float* pb2 = static_cast<float*>(peers->b2[p3]);
    uint64_t* lfl = peers->flags[r], *p1fl = peers->flags[p1], *p2fl = peers->flags[p2], *p3fl = peers->flags[p3];

    const int32_t step = (max_toks > 0x7FFFFFFFLL) ? 0x7FFFFFFF : int32_t(max_toks);
    for (int32_t off = 0; off < num_tokens; off += step) {
        const int32_t chunk = (num_tokens - off < step) ? (num_tokens - off) : step;
        if (tp == 2)      xgmi_ar_wide_chunk_kernel<2><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, partial_in, in_is_f32, static_cast<const uint16_t*>(extra_update_bf16), extra_before_ar, latent_partial_f32, static_cast<const uint16_t*>(latent_norm_w_bf16), static_cast<uint16_t*>(latent_norm_out_bf16), static_cast<const uint16_t*>(streams_in_bf16), static_cast<const uint16_t*>(write_logit_bf16), static_cast<const uint16_t*>(retention_logit_bf16), static_cast<uint16_t*>(streams_out_bf16), static_cast<const uint16_t*>(next_read_logit1), static_cast<const uint16_t*>(next_norm_w1), static_cast<uint16_t*>(next_out1_bf16), static_cast<const uint16_t*>(next_read_logit2), static_cast<const uint16_t*>(next_norm_w2), static_cast<uint16_t*>(next_out2_bf16), off, chunk, hidden_size, latent_dim, max_forget, eps);
        else if (tp == 4) xgmi_ar_wide_chunk_kernel<4><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, partial_in, in_is_f32, static_cast<const uint16_t*>(extra_update_bf16), extra_before_ar, latent_partial_f32, static_cast<const uint16_t*>(latent_norm_w_bf16), static_cast<uint16_t*>(latent_norm_out_bf16), static_cast<const uint16_t*>(streams_in_bf16), static_cast<const uint16_t*>(write_logit_bf16), static_cast<const uint16_t*>(retention_logit_bf16), static_cast<uint16_t*>(streams_out_bf16), static_cast<const uint16_t*>(next_read_logit1), static_cast<const uint16_t*>(next_norm_w1), static_cast<uint16_t*>(next_out1_bf16), static_cast<const uint16_t*>(next_read_logit2), static_cast<const uint16_t*>(next_norm_w2), static_cast<uint16_t*>(next_out2_bf16), off, chunk, hidden_size, latent_dim, max_forget, eps);
        else              xgmi_ar_wide_chunk_kernel<8><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, partial_in, in_is_f32, static_cast<const uint16_t*>(extra_update_bf16), extra_before_ar, latent_partial_f32, static_cast<const uint16_t*>(latent_norm_w_bf16), static_cast<uint16_t*>(latent_norm_out_bf16), static_cast<const uint16_t*>(streams_in_bf16), static_cast<const uint16_t*>(write_logit_bf16), static_cast<const uint16_t*>(retention_logit_bf16), static_cast<uint16_t*>(streams_out_bf16), static_cast<const uint16_t*>(next_read_logit1), static_cast<const uint16_t*>(next_norm_w1), static_cast<uint16_t*>(next_out1_bf16), static_cast<const uint16_t*>(next_read_logit2), static_cast<const uint16_t*>(next_norm_w2), static_cast<uint16_t*>(next_out2_bf16), off, chunk, hidden_size, latent_dim, max_forget, eps);
    }
}

void sybila_xgmi_ar_hc_combine_norm(
    const SybilaXgmiPeers* peers,
    const void* partial_in, int32_t in_is_f32,
    const void* shared_in_bf16, void* y_out_bf16,
    const void* h_in_bf16, const float* inj_w_f32,
    void* h_out_bf16, const void* next_hc_norm_w, void* h_norm_out_bf16,
    int32_t num_tokens, int32_t hidden_size, float eps,
    uint64_t* seq_counter_dev, hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || partial_in == nullptr) return;
    const int32_t tp = (peers != nullptr) ? peers->tp_size : 1;
    if (tp <= 1) {
        hc_tp1_kernel<<<dim3(static_cast<unsigned>(num_tokens)), 256, 0, stream>>>(
            partial_in, in_is_f32, static_cast<const uint16_t*>(shared_in_bf16),
            static_cast<uint16_t*>(y_out_bf16), static_cast<const uint16_t*>(h_in_bf16), inj_w_f32,
            static_cast<uint16_t*>(h_out_bf16), static_cast<const uint16_t*>(next_hc_norm_w),
            static_cast<uint16_t*>(h_norm_out_bf16), num_tokens, hidden_size, eps);
        return;
    }
    if (!host_valid_peers(peers)) return;
    const int32_t r = peers->rank, p1 = peers->peer1;
    const int32_t p2 = (tp >= 4) ? peers->peer2 : r;
    const int32_t p3 = (tp >= 8) ? peers->peer3 : r;
    const uint32_t lt = host_lt_mask(peers);
    const int64_t max_toks = (host_ring_rows(peers) * host_ring_dim(peers)) / int64_t(hidden_size);
    if (max_toks <= 0) return;

    float* lb0 = static_cast<float*>(peers->b0[r]);  float* lb1 = static_cast<float*>(peers->b1[r]);  float* lb2 = static_cast<float*>(peers->b2[r]);
    float* pb0 = static_cast<float*>(peers->b0[p1]); float* pb1 = static_cast<float*>(peers->b1[p2]); float* pb2 = static_cast<float*>(peers->b2[p3]);
    uint64_t* lfl = peers->flags[r], *p1fl = peers->flags[p1], *p2fl = peers->flags[p2], *p3fl = peers->flags[p3];

    const int32_t step = (max_toks > 0x7FFFFFFFLL) ? 0x7FFFFFFF : int32_t(max_toks);
    for (int32_t off = 0; off < num_tokens; off += step) {
        const int32_t chunk = (num_tokens - off < step) ? (num_tokens - off) : step;
        if (tp == 2)      xgmi_ar_hc_chunk_kernel<2><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, partial_in, in_is_f32, static_cast<const uint16_t*>(shared_in_bf16), static_cast<uint16_t*>(y_out_bf16), static_cast<const uint16_t*>(h_in_bf16), inj_w_f32, static_cast<uint16_t*>(h_out_bf16), static_cast<const uint16_t*>(next_hc_norm_w), static_cast<uint16_t*>(h_norm_out_bf16), off, chunk, hidden_size, eps);
        else if (tp == 4) xgmi_ar_hc_chunk_kernel<4><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, partial_in, in_is_f32, static_cast<const uint16_t*>(shared_in_bf16), static_cast<uint16_t*>(y_out_bf16), static_cast<const uint16_t*>(h_in_bf16), inj_w_f32, static_cast<uint16_t*>(h_out_bf16), static_cast<const uint16_t*>(next_hc_norm_w), static_cast<uint16_t*>(h_norm_out_bf16), off, chunk, hidden_size, eps);
        else              xgmi_ar_hc_chunk_kernel<8><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, partial_in, in_is_f32, static_cast<const uint16_t*>(shared_in_bf16), static_cast<uint16_t*>(y_out_bf16), static_cast<const uint16_t*>(h_in_bf16), inj_w_f32, static_cast<uint16_t*>(h_out_bf16), static_cast<const uint16_t*>(next_hc_norm_w), static_cast<uint16_t*>(h_norm_out_bf16), off, chunk, hidden_size, eps);
    }
}

void sybila_xgmi_ar_mhc_combine_norm(
    const SybilaXgmiPeers* peers,
    const void* partial_in, int32_t in_is_f32, const void* extra_in_bf16,
    const void* res_in_4h_bf16, const float* post_mix_f32, const float* comb_mix_f32,
    const float* pre_mix_f32, const void* norm_w_bf16,
    void* res_out_4h_bf16, void* out_normed_bf16, void* aux_staging_bf16,
    int32_t aux_slot, int32_t num_tokens, int32_t hidden_size, float eps,
    uint64_t* seq_counter_dev, hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || partial_in == nullptr ||
        res_in_4h_bf16 == nullptr || post_mix_f32 == nullptr || comb_mix_f32 == nullptr || res_out_4h_bf16 == nullptr) return;
    const int32_t tp = (peers != nullptr) ? peers->tp_size : 1;
    if (tp <= 1) {
        mhc_tp1_kernel<<<dim3(static_cast<unsigned>(num_tokens)), 256, 0, stream>>>(
            partial_in, in_is_f32, static_cast<const uint16_t*>(extra_in_bf16),
            static_cast<const uint16_t*>(res_in_4h_bf16), post_mix_f32, comb_mix_f32, pre_mix_f32,
            static_cast<const uint16_t*>(norm_w_bf16), static_cast<uint16_t*>(res_out_4h_bf16),
            static_cast<uint16_t*>(out_normed_bf16), static_cast<uint16_t*>(aux_staging_bf16),
            aux_slot, num_tokens, hidden_size, eps);
        return;
    }
    if (!host_valid_peers(peers)) return;
    const int32_t r = peers->rank, p1 = peers->peer1;
    const int32_t p2 = (tp >= 4) ? peers->peer2 : r;
    const int32_t p3 = (tp >= 8) ? peers->peer3 : r;
    const uint32_t lt = host_lt_mask(peers);
    const int64_t max_toks = (host_ring_rows(peers) * host_ring_dim(peers)) / int64_t(hidden_size);
    if (max_toks <= 0) return;

    float* lb0 = static_cast<float*>(peers->b0[r]);  float* lb1 = static_cast<float*>(peers->b1[r]);  float* lb2 = static_cast<float*>(peers->b2[r]);
    float* pb0 = static_cast<float*>(peers->b0[p1]); float* pb1 = static_cast<float*>(peers->b1[p2]); float* pb2 = static_cast<float*>(peers->b2[p3]);
    uint64_t* lfl = peers->flags[r], *p1fl = peers->flags[p1], *p2fl = peers->flags[p2], *p3fl = peers->flags[p3];

    const int32_t step = (max_toks > 0x7FFFFFFFLL) ? 0x7FFFFFFF : int32_t(max_toks);
    for (int32_t off = 0; off < num_tokens; off += step) {
        const int32_t chunk = (num_tokens - off < step) ? (num_tokens - off) : step;
        if (tp == 2)      xgmi_ar_mhc_chunk_kernel<2><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, partial_in, in_is_f32, static_cast<const uint16_t*>(extra_in_bf16), static_cast<const uint16_t*>(res_in_4h_bf16), post_mix_f32, comb_mix_f32, pre_mix_f32, static_cast<const uint16_t*>(norm_w_bf16), static_cast<uint16_t*>(res_out_4h_bf16), static_cast<uint16_t*>(out_normed_bf16), static_cast<uint16_t*>(aux_staging_bf16), aux_slot, off, chunk, hidden_size, eps);
        else if (tp == 4) xgmi_ar_mhc_chunk_kernel<4><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, partial_in, in_is_f32, static_cast<const uint16_t*>(extra_in_bf16), static_cast<const uint16_t*>(res_in_4h_bf16), post_mix_f32, comb_mix_f32, pre_mix_f32, static_cast<const uint16_t*>(norm_w_bf16), static_cast<uint16_t*>(res_out_4h_bf16), static_cast<uint16_t*>(out_normed_bf16), static_cast<uint16_t*>(aux_staging_bf16), aux_slot, off, chunk, hidden_size, eps);
        else              xgmi_ar_mhc_chunk_kernel<8><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, partial_in, in_is_f32, static_cast<const uint16_t*>(extra_in_bf16), static_cast<const uint16_t*>(res_in_4h_bf16), post_mix_f32, comb_mix_f32, pre_mix_f32, static_cast<const uint16_t*>(norm_w_bf16), static_cast<uint16_t*>(res_out_4h_bf16), static_cast<uint16_t*>(out_normed_bf16), static_cast<uint16_t*>(aux_staging_bf16), aux_slot, off, chunk, hidden_size, eps);
    }
}

} // namespace sybila::kernels::generic
