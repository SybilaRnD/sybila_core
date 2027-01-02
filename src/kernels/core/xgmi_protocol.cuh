#pragma once

// ============================================================================
// sybila_core: Shared Wait-Free xGMI All-to-All Protocol & Barrier Primitives
// Single source of truth across Tier-0 (generic) and Tier-1 (cdna) so live
// SYBILA_KERNEL_BACKEND=generic|cdna|auto A/B switching NEVER drifts!
// Pure HIP (ZERO inline ASM, Wave32 + Wave64 safe).
// ============================================================================

#include "sybila/ops.h"
#include "kernels/core/arch_traits.cuh"

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila::kernels::core {

// Dedicated Wait-Free All-to-All flag slots inside peers->flags[rank][416..511]
// (strictly disjoint from xgmi_p2p.hip's [0..415]!)
inline constexpr int kU64A2aSeq       = 416;
inline constexpr int kU64A2aCtaArr    = 417; // u32 local multi-CTA arrival counter
inline constexpr int kU64A2aCtaWake   = 418; // u64 monotonic local multi-CTA phase wake
inline constexpr int kU64A2aCountFlag = 432; // [432..439] per-sender monotonic seq
inline constexpr int kU64A2aCountVal  = 440; // [440..447] per-sender count payload
inline constexpr int kU64A2aOffFlag   = 448; // [448..455] per-receiver offset ready seq
inline constexpr int kU64A2aOffVal    = 456; // [456..463] per-receiver base offset payload
inline constexpr int kU64A2aDataFlag  = 464; // [464..471] per-peer data ready seq
inline constexpr int kU64A2aExitFlag  = 472; // [472..479] per-peer exit barrier seq

inline constexpr int kMaxA2aRanks         = 8;
inline constexpr int kMaxCdnaA2aDispCtas  = 24;
inline constexpr int kMaxCdnaA2aCombCtas  = 64;

struct A2aPeerTable {
    uint8_t*  buf[kMaxA2aRanks];
    uint64_t* flags[kMaxA2aRanks];
};

// Zero-spill register-resident 8-slot int32 accessors (100% VGPR/SGPR, 0 B scratch!)
__device__ __forceinline__ int32_t get_r8(
    int32_t v0, int32_t v1, int32_t v2, int32_t v3,
    int32_t v4, int32_t v5, int32_t v6, int32_t v7,
    int idx)
{
    switch (idx) {
        case 0:  return v0;
        case 1:  return v1;
        case 2:  return v2;
        case 3:  return v3;
        case 4:  return v4;
        case 5:  return v5;
        case 6:  return v6;
        default: return v7;
    }
}

__device__ __forceinline__ void set_r8(
    int32_t& v0, int32_t& v1, int32_t& v2, int32_t& v3,
    int32_t& v4, int32_t& v5, int32_t& v6, int32_t& v7,
    int idx, int32_t val)
{
    switch (idx) {
        case 0:  v0 = val; break;
        case 1:  v1 = val; break;
        case 2:  v2 = val; break;
        case 3:  v3 = val; break;
        case 4:  v4 = val; break;
        case 5:  v5 = val; break;
        case 6:  v6 = val; break;
        default: v7 = val; break;
    }
}

__device__ __forceinline__ int32_t get_and_inc_r8(
    int32_t& v0, int32_t& v1, int32_t& v2, int32_t& v3,
    int32_t& v4, int32_t& v5, int32_t& v6, int32_t& v7,
    int idx)
{
    switch (idx) {
        case 0:  return v0++;
        case 1:  return v1++;
        case 2:  return v2++;
        case 3:  return v3++;
        case 4:  return v4++;
        case 5:  return v5++;
        case 6:  return v6++;
        default: return v7++;
    }
}

// Compile-time constant index switch guarantees 100% SGPR/VGPR register promotion (0 B spill!).
template <typename T>
__device__ __forceinline__ T* select_peer_ptr(T* const (&arr)[kMaxA2aRanks], int idx) {
    switch (idx) {
        case 0:  return arr[0];
        case 1:  return arr[1];
        case 2:  return arr[2];
        case 3:  return arr[3];
        case 4:  return arr[4];
        case 5:  return arr[5];
        case 6:  return arr[6];
        default: return arr[7];
    }
}

struct A2aBufferLayout {
    size_t dispatch_x_off;
    size_t dispatch_eid_off;
    size_t dispatch_wt_off;
    size_t dispatch_meta_off;
    size_t combine_x_off;
};

inline constexpr size_t host_align_up_256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

inline A2aBufferLayout host_compute_a2a_layout(
    int32_t max_tokens_per_rank,
    int32_t hidden_size,
    int32_t topk,
    int32_t world_size) noexcept
{
    const size_t local_slots = static_cast<size_t>(max_tokens_per_rank) * static_cast<size_t>(topk);
    const size_t max_recv    = local_slots * static_cast<size_t>(world_size);

    A2aBufferLayout lay{};
    size_t cur = 1024ULL; // 1024 B rank-private CTA scratch header
    lay.dispatch_x_off = cur;
    cur += host_align_up_256(max_recv * static_cast<size_t>(hidden_size) * sizeof(uint16_t));
    lay.dispatch_eid_off = cur;
    cur += host_align_up_256(max_recv * sizeof(int32_t));
    lay.dispatch_wt_off = cur;
    cur += host_align_up_256(max_recv * sizeof(float));
    lay.dispatch_meta_off = cur;
    cur += host_align_up_256(max_recv * sizeof(uint64_t));
    lay.combine_x_off = cur;
    return lay;
}

inline bool host_build_a2a_peer_table(
    const SybilaXgmiPeers* peers,
    void* const* peer_a2a_scratch,
    A2aPeerTable& out_tbl) noexcept
{
    if (peers == nullptr) return false;
    const int32_t W = peers->tp_size;
    if (W < 2 || W > kMaxA2aRanks) return false;
    if (peers->rank < 0 || peers->rank >= W) return false;
    for (int i = 0; i < kMaxA2aRanks; ++i) {
        out_tbl.buf[i]   = nullptr;
        out_tbl.flags[i] = nullptr;
    }
    for (int i = 0; i < W; ++i) {
        void* p = (peer_a2a_scratch != nullptr && peer_a2a_scratch[i] != nullptr)
            ? peer_a2a_scratch[i]
            : peers->b0[i];
        if (p == nullptr || peers->flags[i] == nullptr) return false;
        out_tbl.buf[i]   = static_cast<uint8_t*>(p);
        out_tbl.flags[i] = peers->flags[i];
    }
    return true;
}

// Bit-packing matching include/sybila/dp_ep.hpp:
//   bits [31: 0] : src_tok  (uint32_t)
//   bits [47:32] : src_k    (uint16_t)
//   bits [63:48] : src_rank (uint16_t)
__device__ __forceinline__ uint64_t pack_src_meta(int32_t src_rank, int32_t src_tok, int32_t src_k) {
    return (static_cast<uint64_t>(static_cast<uint16_t>(src_rank)) << 48) |
           (static_cast<uint64_t>(static_cast<uint16_t>(src_k)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(src_tok));
}

__device__ __forceinline__ int32_t unpack_src_rank(uint64_t meta) {
    return static_cast<int32_t>((meta >> 48) & 0xFFFFULL);
}

__device__ __forceinline__ int32_t unpack_src_k(uint64_t meta) {
    return static_cast<int32_t>((meta >> 32) & 0xFFFFULL);
}

__device__ __forceinline__ int32_t unpack_src_tok(uint64_t meta) {
    return static_cast<int32_t>(meta & 0xFFFFFFFFULL);
}

// Internal staging metadata extension for zero-overhead (tok, dst_rank) x_bf16 dedup:
//   src_rank is strictly in [0..7] (bits [50:48]), leaving bits [63:51] (13 bits, 0..8191)
//   available inside internal dispatch_meta staging to encode `dup_delta = idx - first_idx`.
//   Receiver strips bits [63:51] before writing caller-visible recv_src_meta!
inline constexpr uint64_t kA2aCleanMetaMask = 0x0007FFFFFFFFFFFFULL;
inline constexpr int32_t  kA2aMaxDupDelta   = 8191;

__device__ __forceinline__ uint64_t pack_a2a_stage_meta(
    int32_t src_rank, int32_t src_tok, int32_t src_k, int32_t dup_delta)
{
    return (pack_src_meta(src_rank, src_tok, src_k) & kA2aCleanMetaMask) |
           (static_cast<uint64_t>(static_cast<uint32_t>(dup_delta) & 0x1FFFu) << 51);
}

__device__ __forceinline__ int32_t unpack_a2a_stage_dup_delta(uint64_t stage_meta) {
    return static_cast<int32_t>((stage_meta >> 51) & 0x1FFFULL);
}

__device__ __forceinline__ uint64_t strip_a2a_stage_meta(uint64_t stage_meta) {
    return stage_meta & kA2aCleanMetaMask;
}

// Exact inverse of ep_expert_range(num_experts, ep_size, ep_rank)
__device__ __forceinline__ void map_expert_to_rank(
    int32_t eid, int32_t num_experts, int32_t world_size,
    int32_t& dst_rank, int32_t& local_eid)
{
    if (eid < 0 || num_experts <= 0 || eid >= num_experts) {
        dst_rank  = -1;
        local_eid = -1;
        return;
    }
    if (world_size <= 1) {
        dst_rank  = 0;
        local_eid = eid;
        return;
    }
    const int32_t base  = num_experts / world_size;
    const int32_t rem   = num_experts % world_size;
    const int32_t split = rem * (base + 1);
    if (eid < split) {
        const int32_t stride = base + 1;
        dst_rank  = eid / stride;
        local_eid = eid - dst_rank * stride;
    } else if (base > 0) {
        const int32_t off = eid - split;
        dst_rank  = rem + (off / base);
        local_eid = off - (dst_rank - rem) * base;
    } else {
        dst_rank  = -1;
        local_eid = -1;
    }
}

// Typed nontemporal load/store templates (replaces 8+ type-only wrappers!)
template <typename T>
__device__ __forceinline__ T nt_load(const T* p) {
    return __builtin_nontemporal_load(p);
}

template <typename T>
__device__ __forceinline__ void nt_store(T* p, T v) {
    __builtin_nontemporal_store(v, p);
}

template <>
__device__ __forceinline__ uint4 nt_load<uint4>(const uint4* p) {
    using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
    const U32x4 r = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(p));
    return make_uint4(r[0], r[1], r[2], r[3]);
}

template <>
__device__ __forceinline__ void nt_store<uint4>(uint4* p, uint4 v) {
    using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
    const U32x4 r = {v.x, v.y, v.z, v.w};
    __builtin_nontemporal_store(r, reinterpret_cast<U32x4*>(p));
}

__device__ __forceinline__ uint32_t* u32_flag_ptr(uint64_t* flags, int u64_off) {
    return reinterpret_cast<uint32_t*>(flags + u64_off);
}

__device__ __forceinline__ void store_val_sys_u64(uint64_t* peer_slot, uint64_t val) {
    __hip_atomic_store(peer_slot, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ uint64_t load_val_sys_u64(const uint64_t* local_slot) {
    return __hip_atomic_load(local_slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void signal_sys_u64(uint64_t* peer_flag, uint64_t seq) {
    __hip_atomic_store(peer_flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Relaxed poll inside spin loop (ZERO buffer_invl2 inside spin!) + single ACQUIRE fence on exit.
// Optional LowPrio=true drops wave priority during spin on CDNA without hurting Tier-0 portability.
template <bool LowPrio = false>
__device__ __forceinline__ void wait_sys_u64(const uint64_t* local_flag, uint64_t target) {
    if (__hip_atomic_load(local_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < target) {
        if constexpr (LowPrio) {
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_s_setprio(0);
#endif
        }
        while (__hip_atomic_load(local_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < target) {
            spin_pause();
        }
        if constexpr (LowPrio) {
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_s_setprio(1);
#endif
        }
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Unified multi-CTA arrive-and-run-last barrier (replaces 5+ copy-pasted inline barrier blocks!).
// DO_WAKE=true wakes sibling CTAs via monotonic `wake_target` and calls `__syncthreads()`;
// DO_WAKE=false is used for final kernel exit barriers where non-last CTAs simply exit.
template <bool DO_WAKE, typename LastFn>
__device__ __forceinline__ void cta_arrive_and_run_last(
    uint64_t* local_flags,
    int arr_slot,
    int wake_slot,
    int tid,
    int nctas,
    uint64_t wake_target,
    LastFn&& on_last_cta)
{
    if (tid == 0) {
        const uint32_t arr =
            __hip_atomic_fetch_add(u32_flag_ptr(local_flags, arr_slot), 1u,
                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (arr == static_cast<uint32_t>(nctas)) {
            __hip_atomic_store(u32_flag_ptr(local_flags, arr_slot), 0u,
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            on_last_cta();
            if constexpr (DO_WAKE) {
                __hip_atomic_store(&local_flags[wake_slot], wake_target,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        } else if constexpr (DO_WAKE) {
            while (__hip_atomic_load(&local_flags[wake_slot], __ATOMIC_RELAXED,
                                     __HIP_MEMORY_SCOPE_AGENT) < wake_target) {
                spin_pause();
            }
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    if constexpr (DO_WAKE) {
        __syncthreads();
    }
}

} // namespace sybila::kernels::core
