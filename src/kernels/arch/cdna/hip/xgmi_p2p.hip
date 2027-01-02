// ============================================================================
// sybila_core: Unified 64-Bit Wrap-Free Wait-Free UVA P2P xGMI Collectives
//
// Exports (include/sybila/ops.h Section A1):
//   - sybila_xgmi_barrier                   (1x wbl2, s_sleep 1, L1-only invl1, flags[256..319])
//   - sybila_xgmi_allreduce                 (1-Shot FullMesh / Tree4 / Butterfly + Persistent RS+AG!)
//   - sybila_xgmi_allgather                 (16B uint4 vectorized, 0 g/C divs, any cube topo!)
//   - sybila_xgmi_argmax_reduce             (0ULL -> 0 guard, auto-reset, Tree4 + Butterfly!)
//   - sybila_uva_p2p_copy_bf16              (vectorized 16B nontemporal UVA P2P copy + tail)
//   - sybila_xgmi_ar_residual_rmsnorm       (fused AR + Residual + RMSNorm, FullMesh/Tree4/RS+AG!)
//   - sybila_xgmi_ar_wide_write_read_norm   (3-stream WideRes + #173 single-stream MTP + latent!)
//   - sybila_xgmi_ar_hc_combine_norm        (Qwen4 4-stream HC inject + Gemma RMSNorm, Tree4 + BF16_HOP0!)
//   - sybila_xgmi_ar_mhc_combine_norm       (DSV4.1 4-stream mHC post/collapse/RMSNorm/aux, Tree4 + prefetch!)
//
// CDNA (gfx90a / gfx942 / gfx950) Memory Coherence & ISA Guarantees:
//   - NEVER -ffast-math, NEVER -fgpu-flush-denormals-to-zero.
//   - 0 VGPR/SGPR spills & 0 B private_segment_fixed_size across all kernels.
//   - LLVM IR __builtin_nontemporal_{load,store} -> glc+slc with full GCNHazardRecognizer.
//   - PER-WAVE `s_waitcnt vmcnt(0)` STRICTLY BEFORE `__syncthreads()` ahead of EVERY peer signal!
//   - 0 decode `buffer_wbl2` / `buffer_invl2`; quiet `s_sleep 1` spin; bit-permuted per-CTA flags!
//   - Lossless BF16_HOP0 (in_is_f32 == 0 && !extra_before_ar) across ALL T >= 1, Butterfly/Tree4/RS+AG!
//   - Zero-hardcode KFD sysfs + HIP topology discovery (PP-safe multi-entry cache, loopback-safe grids).
// ============================================================================

#include "sybila/ops.h"
#include "sybila/types.hpp"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/cdna_intrinsics.cuh"
#include "kernels/core/math_safe.cuh"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#ifdef __linux__
#include <dirent.h>
#endif

namespace sybila_xgmi {

using U32x4 = uint32_t __attribute__((ext_vector_type(4)));

// ============================================================================
// Exact IEEE-754 RNE BF16 Conversions & gfx90a Memory Primitives
// ============================================================================
__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __builtin_bit_cast(float, u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rne(float a, float b) {
    const uint32_t ua = __builtin_bit_cast(uint32_t, a);
    const uint32_t ub = __builtin_bit_cast(uint32_t, b);
    const uint32_t ha = ((ua & 0x7FFFFFFFu) > 0x7F800000u) ? (ua | 0x00400000u) : (ua + 0x7FFFu + ((ua >> 16) & 1u));
    const uint32_t hb = ((ub & 0x7FFFFFFFu) > 0x7F800000u) ? (ub | 0x00400000u) : (ub + 0x7FFFu + ((ub >> 16) & 1u));
    return __builtin_amdgcn_perm(hb, ha, 0x07060302u);
}

__device__ __forceinline__ void unpack_u4_bf16_to_f32(uint4 v, float out[8]) {
    const uint32_t w0 = v.x, w1 = v.y, w2 = v.z, w3 = v.w;
    out[0] = bf16_to_f32(static_cast<uint16_t>(w0 & 0xFFFFu));
    out[1] = bf16_to_f32(static_cast<uint16_t>(w0 >> 16));
    out[2] = bf16_to_f32(static_cast<uint16_t>(w1 & 0xFFFFu));
    out[3] = bf16_to_f32(static_cast<uint16_t>(w1 >> 16));
    out[4] = bf16_to_f32(static_cast<uint16_t>(w2 & 0xFFFFu));
    out[5] = bf16_to_f32(static_cast<uint16_t>(w2 >> 16));
    out[6] = bf16_to_f32(static_cast<uint16_t>(w3 & 0xFFFFu));
    out[7] = bf16_to_f32(static_cast<uint16_t>(w3 >> 16));
}

__device__ __forceinline__ uint4 pack_f32_to_u4_bf16(const float in[8]) {
    return make_uint4(
        f32x2_to_bf16x2_rne(in[0], in[1]),
        f32x2_to_bf16x2_rne(in[2], in[3]),
        f32x2_to_bf16x2_rne(in[4], in[5]),
        f32x2_to_bf16x2_rne(in[6], in[7]));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return sybila::kernels::core::safe_sigmoid_f32(x);
}

__device__ __forceinline__ float det_add(float mine, float peer, bool my_rank_lt_peer) {
    return my_rank_lt_peer ? (mine + peer) : (peer + mine);
}

// LLVM IR nontemporal load/store (emits glc+slc with full GCNHazardRecognizer!)
__device__ __forceinline__ float4 glc_load_f4(const float4* ptr) {
    U32x4 r = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(ptr));
    uint32_t r0 = r[0], r1 = r[1], r2 = r[2], r3 = r[3];
    return make_float4(
        __builtin_bit_cast(float, r0), __builtin_bit_cast(float, r1),
        __builtin_bit_cast(float, r2), __builtin_bit_cast(float, r3));
}

__device__ __forceinline__ uint4 glc_load_u4(const uint4* ptr) {
    U32x4 r = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(ptr));
    return make_uint4(r[0], r[1], r[2], r[3]);
}

__device__ __forceinline__ uint64_t glc_load_u64(const uint64_t* ptr) {
    return __builtin_nontemporal_load(ptr);
}

__device__ __forceinline__ void glc_slc_store_f4(float4* ptr, float4 val) {
    float fx = val.x, fy = val.y, fz = val.z, fw = val.w;
    U32x4 v = {
        __builtin_bit_cast(uint32_t, fx), __builtin_bit_cast(uint32_t, fy),
        __builtin_bit_cast(uint32_t, fz), __builtin_bit_cast(uint32_t, fw)
    };
    __builtin_nontemporal_store(v, reinterpret_cast<U32x4*>(ptr));
}

__device__ __forceinline__ void glc_slc_store_u4(uint4* ptr, uint4 val) {
    U32x4 v = {val.x, val.y, val.z, val.w};
    __builtin_nontemporal_store(v, reinterpret_cast<U32x4*>(ptr));
}

__device__ __forceinline__ void glc_slc_store_u64(uint64_t* ptr, uint64_t val) {
    __builtin_nontemporal_store(val, ptr);
}

__device__ __forceinline__ void wave_drain_vmcnt() {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}

constexpr uint32_t kLtHostStaged = 8u;

__device__ __forceinline__ void xgmi_signal_uc64(uint64_t* peer_flag, uint64_t seq, bool host_staged = false) {
#if defined(__gfx942__) || defined(__gfx950__)
    (void)host_staged;
    __hip_atomic_store(peer_flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    if (host_staged) {
        __hip_atomic_store(peer_flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    } else {
        asm volatile("" ::: "memory");
        __hip_atomic_store(peer_flag, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
#endif
}

// Quiet s_sleep 1 spin-wait with 0-cycle fast path + system ACQUIRE fence on gfx942/950 or host-staged PCIe
__device__ __forceinline__ void xgmi_wait_ge_uc64(const uint64_t* flag, uint64_t target, bool host_staged = false) {
    if (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) >= target) {
#if defined(__gfx942__) || defined(__gfx950__)
        (void)host_staged;
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        if (host_staged) {
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        } else {
            asm volatile("" ::: "memory");
        }
#endif
        return;
    }
    __builtin_amdgcn_s_setprio(0);
    while (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < target) {
        asm volatile("s_sleep 1" ::: "memory");
    }
    __builtin_amdgcn_s_setprio(1);
#if defined(__gfx942__) || defined(__gfx950__)
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    if (host_staged) {
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    } else {
        asm volatile("" ::: "memory");
    }
#endif
}

__device__ __forceinline__ void xgmi_wait_ge_sleep64(const uint64_t* flag, uint64_t target, bool host_staged = false) {
    xgmi_wait_ge_uc64(flag, target, host_staged);
}

// ONLY for Hop 0 of standalone sybila_xgmi_barrier (1x buffer_wbl2 on release)
__device__ __forceinline__ void xgmi_signal_sys_rel64(uint64_t* peer_flag, uint64_t seq) {
    __hip_atomic_store(peer_flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Bit-permuted per-CTA flag slot inside [0..63]:
//   1-to-1 bijection on [0..63], maps 0 -> 0, spreads bid=0..7 across 8 distinct
//   64B sectors / 4 128B cache lines -> eliminates false sharing on decode batches!
__device__ __forceinline__ int cta_flag_slot(int bid) {
    return ((bid & 7) << 3) | (bid >> 3);
}

// Full-mesh 1-shot flag slot inside [0..191]:
//   SINGLE_TOK (T==1): r*16 puts every sender r in [0..7] on its OWN 128B cache line!
//   Multi-tok (T*TP<=64): (bid*TP + r)*2 spreads 16B apart strictly inside [0..126] < 192!
template <int TP_SIZE, bool SINGLE_TOK>
__device__ __forceinline__ int fullmesh_flag_slot(int bid, int r) {
    if constexpr (SINGLE_TOK) {
        return r << 4;
    } else {
        return (bid * TP_SIZE + r) << 1;
    }
}

// Zero-spill register-promoted 8-rank peer pointer table (for 1-Shot Full-Mesh Push)
struct PeerPtrTable8 {
    void*     b0[8];
    uint64_t* flags[8];
};

template <typename T>
__device__ __forceinline__ T* select_peer8(T* const (&arr)[8], int idx) {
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

__device__ __forceinline__ void store_bf16_12_uc(uint16_t* __restrict__ dst, int lane, const float in[12]) {
    uint2* p = reinterpret_cast<uint2*>(dst);
    __builtin_nontemporal_store(f32x2_to_bf16x2_rne(in[0],  in[1]),  &p[lane * 3 + 0].x);
    __builtin_nontemporal_store(f32x2_to_bf16x2_rne(in[2],  in[3]),  &p[lane * 3 + 0].y);
    __builtin_nontemporal_store(f32x2_to_bf16x2_rne(in[4],  in[5]),  &p[lane * 3 + 1].x);
    __builtin_nontemporal_store(f32x2_to_bf16x2_rne(in[6],  in[7]),  &p[lane * 3 + 1].y);
    __builtin_nontemporal_store(f32x2_to_bf16x2_rne(in[8],  in[9]),  &p[lane * 3 + 2].x);
    __builtin_nontemporal_store(f32x2_to_bf16x2_rne(in[10], in[11]), &p[lane * 3 + 2].y);
}

__device__ __forceinline__ void store_raw_bf16_12_uc(uint16_t* __restrict__ dst, const uint16_t* __restrict__ src, int lane) {
    const uint2* sp = reinterpret_cast<const uint2*>(src);
    uint2*       dp = reinterpret_cast<uint2*>(dst);
    const uint2 a = sp[lane * 3 + 0], b = sp[lane * 3 + 1], c = sp[lane * 3 + 2];
    __builtin_nontemporal_store(a.x, &dp[lane * 3 + 0].x);
    __builtin_nontemporal_store(a.y, &dp[lane * 3 + 0].y);
    __builtin_nontemporal_store(b.x, &dp[lane * 3 + 1].x);
    __builtin_nontemporal_store(b.y, &dp[lane * 3 + 1].y);
    __builtin_nontemporal_store(c.x, &dp[lane * 3 + 2].x);
    __builtin_nontemporal_store(c.y, &dp[lane * 3 + 2].y);
}

__device__ __forceinline__ void load_bf16_12_glc(const uint16_t* __restrict__ src, int lane, float out[12]) {
    const uint2* p = reinterpret_cast<const uint2*>(src);
    const uint32_t ax = __builtin_nontemporal_load(&p[lane * 3 + 0].x);
    const uint32_t ay = __builtin_nontemporal_load(&p[lane * 3 + 0].y);
    const uint32_t bx = __builtin_nontemporal_load(&p[lane * 3 + 1].x);
    const uint32_t by = __builtin_nontemporal_load(&p[lane * 3 + 1].y);
    const uint32_t cx = __builtin_nontemporal_load(&p[lane * 3 + 2].x);
    const uint32_t cy = __builtin_nontemporal_load(&p[lane * 3 + 2].y);
    out[0]  = bf16_to_f32(uint16_t(ax & 0xFFFFu)); out[1]  = bf16_to_f32(uint16_t(ax >> 16));
    out[2]  = bf16_to_f32(uint16_t(ay & 0xFFFFu)); out[3]  = bf16_to_f32(uint16_t(ay >> 16));
    out[4]  = bf16_to_f32(uint16_t(bx & 0xFFFFu)); out[5]  = bf16_to_f32(uint16_t(bx >> 16));
    out[6]  = bf16_to_f32(uint16_t(by & 0xFFFFu)); out[7]  = bf16_to_f32(uint16_t(by >> 16));
    out[8]  = bf16_to_f32(uint16_t(cx & 0xFFFFu)); out[9]  = bf16_to_f32(uint16_t(cx >> 16));
    out[10] = bf16_to_f32(uint16_t(cy & 0xFFFFu)); out[11] = bf16_to_f32(uint16_t(cy >> 16));
}

// ============================================================================
// Wave64 & Block Reductions (100% deterministic, 1-cycle symmetric DPP!)
// ============================================================================
__device__ __forceinline__ float warp_sum_f32(float v) {
    // 1-cycle symmetric DPP (0x0B1/0x04E/0x141/0x140) + v_readlane_b32:
    // 0 LDS ds_swizzle/ds_bpermute round-trips, 0-ULP bit-exact binary tree!
    return sybila::kernels::cdna_core::wave64_sum_dpp(v);
}

__device__ __forceinline__ float sum6_deterministic(const float s[6]) {
    return ((s[0] + s[1]) + (s[2] + s[3])) + (s[4] + s[5]);
}

__device__ __forceinline__ float block_sum_256(float v, float s_wave[4]) {
    const int wave = int(threadIdx.x) >> 6;
    const int lane = int(threadIdx.x) & 63;
    float wsum = warp_sum_f32(v);
    if (lane == 0) s_wave[wave] = wsum;
    __syncthreads();
    float tot = (s_wave[0] + s_wave[1]) + (s_wave[2] + s_wave[3]);
    __syncthreads();
    return tot;
}

template <int BLOCK_THR>
__device__ __forceinline__ float block_sum_det(float v, float s_wave[BLOCK_THR / 64]) {
    constexpr int kWaves = BLOCK_THR / 64;
    const int wave = int(threadIdx.x) >> 6;
    const int lane = int(threadIdx.x) & 63;
    const float wsum = warp_sum_f32(v);
    if (lane == 0) s_wave[wave] = wsum;
    __syncthreads();
    float tot = 0.0f;
    if constexpr (kWaves == 4) {
        tot = (s_wave[0] + s_wave[1]) + (s_wave[2] + s_wave[3]);
    } else if constexpr (kWaves == 6) {
        tot = ((s_wave[0] + s_wave[1]) + (s_wave[2] + s_wave[3])) + (s_wave[4] + s_wave[5]);
    } else if constexpr (kWaves == 8) {
        tot = ((s_wave[0] + s_wave[1]) + (s_wave[2] + s_wave[3])) +
              ((s_wave[4] + s_wave[5]) + (s_wave[6] + s_wave[7]));
    } else if constexpr (kWaves == 10) {
        tot = (((s_wave[0] + s_wave[1]) + (s_wave[2] + s_wave[3])) +
               ((s_wave[4] + s_wave[5]) + (s_wave[6] + s_wave[7]))) +
              (s_wave[8] + s_wave[9]);
    } else {
        #pragma unroll
        for (int w = 0; w < kWaves; ++w) tot += s_wave[w];
    }
    __syncthreads();
    return tot;
}

// ============================================================================
// 64-Bit Wrap-Free Flag Layout inside uint64_t flags[rank][0..511] (4 KiB = 32 CLs)
//   CL  0.. 3 [u64   0.. 63]: DATA0[0..63] (64 per-CTA slots -> 1-CTA/tok for ALL T<=64!)
//   CL  4.. 7 [u64  64..127]: DATA1[0..63]
//   CL  8..11 [u64 128..191]: DATA2[0..63]
//   CL 12     [u64 192]     : LOCAL_DONE (u32)
//   CL 13     [u64 208]     : GLOBAL_SEQ64 (64-bit monotonic authority!)
//   CL 14     [u64 224]     : PF_ARR (u32)
//   CL 15     [u64 240]     : PF_WAKE64 (64-bit monotonic phase wake)
//   CL 16..19 [u64 256..319]: Dedicated sybila_xgmi_barrier (BAR_SEQ, BAR0, BAR1, BAR2)
//   CL 20..25 [u64 320..415]: PF_FREE0/1/2, PF_DATA0/1/2 (128B isolated!)
// ============================================================================
constexpr int kU64Data0     = 0;
constexpr int kU64Data1     = 64;
constexpr int kU64Data2     = 128;
constexpr int kU64LocalDone = 192;
constexpr int kU64GlobalSeq = 208;
constexpr int kU64PfArr     = 224;
constexpr int kU64PfWake    = 240;
constexpr int kU64BarSeq    = 256;
constexpr int kU64Bar0      = 272;
constexpr int kU64Bar1      = 288;
constexpr int kU64Bar2      = 304;
constexpr int kU64PfFree0   = 320;
constexpr int kU64PfFree1   = 336;
constexpr int kU64PfFree2   = 352;
constexpr int kU64PfData0   = 368;
constexpr int kU64PfData1   = 384;
constexpr int kU64PfData2   = 400;

constexpr int64_t kRingMaxToks = 64;

__device__ __forceinline__ uint32_t* u32_ptr(uint64_t* flags, int u64_off) {
    return reinterpret_cast<uint32_t*>(flags + u64_off);
}

static inline uint32_t host_lt_mask(const SybilaXgmiPeers* peers) {
    uint32_t m = 0u;
    if (peers->rank < peers->peer1) m |= 1u;
    if (peers->rank < peers->peer2) m |= 2u;
    if (peers->rank < peers->peer3) m |= 4u;
    if (sybila::xgmi_topo_is_host_staged(peers->topo_mode)) m |= kLtHostStaged;
    return m;
}

static inline int64_t host_ring_dim(const SybilaXgmiPeers* peers) {
    return (peers != nullptr && peers->ring_max_dim > 0) ? int64_t(peers->ring_max_dim) : 3840LL;
}

static inline int64_t host_ring_rows(const SybilaXgmiPeers* peers) {
    return (peers != nullptr && peers->ring_max_rows > 0)
        ? int64_t(peers->ring_max_rows)
        : (8LL * kRingMaxToks);
}

// Multi-entry PP-safe xGMI topology resolver:
//   - Zero cache thrashing under PP > 1 (16-entry cache keyed by b0[0], b0[tp-1], tp, r, p1, p2)
//   - Queries KFD sysfs (/sys/class/kfd/kfd/topology/nodes/*/io_links/*) + HIP hop/perf rank
//     so ROCm 10's weight 15 vs 30 vs 45 links are ALWAYS distinguished accurately!
//   - Detects loopback (shared GPU) so multi-stream 1-GPU tests cap CTA count safely.
//   - Decodes SybilaXgmiPeers::topo_mode bitfield (0/1/2/3/4/5 + RS+AG cube coordinates).
struct ResolvedXgmiTopo {
    bool    use_tree4         = false;
    bool    is_tree4_hub      = false;
    bool    is_full_mesh      = false;
    bool    is_host_staged    = false;
    bool    cube_coord_ok     = false;
    int32_t cube_coord        = 0;
    int32_t max_ranks_per_gpu = 1;
};

static inline int host_env_direct_tree() {
    static const int kVal = []() -> int {
        const char* env = std::getenv("SYBILA_XGMI_DIRECT_TREE");
        if (env == nullptr || env[0] == '\0') return -1;
        if (env[0] == '0') return 0;
        if (env[0] == '1') return 1;
        return -1;
    }();
    return kVal;
}

#ifdef __linux__
static inline bool host_kfd_probe_pair_cost(int dev_a, int dev_b, int& out_weight, uint64_t& out_bw, bool& out_xgmi) {
    out_weight = 1000;
    out_bw     = 0;
    out_xgmi   = false;
    if (dev_a == dev_b || dev_a < 0 || dev_b < 0) return false;

    auto get_dom_loc = [](int dev_id, uint64_t& dom, uint64_t& loc) -> bool {
        char bdf[64] = {};
        if (hipDeviceGetPCIBusId(bdf, static_cast<int>(sizeof(bdf)), dev_id) == hipSuccess) {
            unsigned int d = 0, b = 0, dv = 0, fn = 0;
            if (std::sscanf(bdf, "%x:%x:%x.%x", &d, &b, &dv, &fn) == 4) {
                dom = d;
                loc = ((b & 0xFFu) << 8) | ((dv & 0x1Fu) << 3) | (fn & 0x7u);
                return true;
            }
        }
        int idom = 0, ibus = -1, idev = -1;
        (void)hipDeviceGetAttribute(&idom, hipDeviceAttributePciDomainID, dev_id);
        if (hipDeviceGetAttribute(&ibus, hipDeviceAttributePciBusId, dev_id) == hipSuccess &&
            hipDeviceGetAttribute(&idev, hipDeviceAttributePciDeviceId, dev_id) == hipSuccess) {
            dom = static_cast<uint64_t>(idom);
            loc = ((static_cast<uint64_t>(ibus) & 0xFFULL) << 8) |
                  ((static_cast<uint64_t>(idev) & 0x1FULL) << 3);
            return true;
        }
        return false;
    };

    uint64_t dom_a = 0, loc_a = 0, dom_b = 0, loc_b = 0;
    if (!get_dom_loc(dev_a, dom_a, loc_a) || !get_dom_loc(dev_b, dom_b, loc_b)) return false;

    constexpr const char* kRoot = "/sys/class/kfd/kfd/topology/nodes";
    DIR* dir = ::opendir(kRoot);
    if (!dir) return false;

    int node_a = -1, node_b = -1;
    while (struct dirent* ent = ::readdir(dir)) {
        if (ent->d_name[0] < '0' || ent->d_name[0] > '9') continue;
        std::ifstream ifs(std::string(kRoot) + "/" + ent->d_name + "/properties");
        if (!ifs) continue;
        std::string k;
        uint64_t v = 0, gpu_id = 0, dom = 0, loc = 0;
        bool has_loc = false;
        while (ifs >> k >> v) {
            if (k == "gpu_id") gpu_id = v;
            else if (k == "domain") dom = v;
            else if (k == "location_id") { loc = v; has_loc = true; }
        }
        if (gpu_id == 0 || !has_loc) continue;
        const int nid = std::atoi(ent->d_name);
        if (dom == dom_a && loc == loc_a) node_a = nid;
        if (dom == dom_b && loc == loc_b) node_b = nid;
    }
    ::closedir(dir);
    if (node_a < 0 || node_b < 0) return false;

    const std::string io_path = std::string(kRoot) + "/" + std::to_string(node_a) + "/io_links";
    DIR* iodir = ::opendir(io_path.c_str());
    if (!iodir) return false;
    bool found = false;
    while (struct dirent* ent = ::readdir(iodir)) {
        if (ent->d_name[0] < '0' || ent->d_name[0] > '9') continue;
        std::ifstream ifs(io_path + "/" + ent->d_name + "/properties");
        if (!ifs) continue;
        std::string k;
        uint64_t v = 0, ltype = 0, to = 0, wt = 0, maxbw = 0, minbw = 0;
        bool has_to = false;
        while (ifs >> k >> v) {
            if (k == "type") ltype = v;
            else if (k == "node_to") { to = v; has_to = true; }
            else if (k == "weight") wt = v;
            else if (k == "max_bandwidth") maxbw = v;
            else if (k == "min_bandwidth") minbw = v;
        }
        if (has_to && static_cast<int>(to) == node_b) {
            out_xgmi   = (ltype == 11ULL);
            out_weight = (wt > 0) ? static_cast<int>(wt) : 1000;
            out_bw     = (maxbw > 0) ? maxbw : minbw;
            found      = true;
            break;
        }
    }
    ::closedir(iodir);
    return found;
}
#endif

static inline int64_t host_pair_link_cost(int dev_a, int dev_b, bool& out_is_direct_xgmi) {
    out_is_direct_xgmi = false;
    if (dev_a == dev_b || dev_a < 0 || dev_b < 0) return 0;

    int wt = 1000;
    uint64_t bw = 0;
    bool is_xgmi = false;
#ifdef __linux__
    if (host_kfd_probe_pair_cost(dev_a, dev_b, wt, bw, is_xgmi)) {
        out_is_direct_xgmi = is_xgmi && (wt <= 15) && (bw > 0);
        int64_t cost = (is_xgmi ? 0LL : 1000000LL) + int64_t(wt) * 1000LL;
        cost -= int64_t(std::min<uint64_t>(bw, 500000ULL) / 100ULL);
        return cost;
    }
#endif
    uint32_t lt = 0, hops = 10;
    if (hipExtGetLinkTypeAndHopCount(dev_a, dev_b, &lt, &hops) != hipSuccess) hops = 10;
    int perf = 100;
    if (hipDeviceGetP2PAttribute(&perf, hipDevP2PAttrPerformanceRank, dev_a, dev_b) != hipSuccess || perf < 0) {
        perf = 100;
    }
    out_is_direct_xgmi = (hops == 1);
    return int64_t(hops) * 15000LL + int64_t(perf) * 100LL;
}

static inline ResolvedXgmiTopo host_resolve_topo(const SybilaXgmiPeers* peers) {
    ResolvedXgmiTopo out{};
    if (peers == nullptr) return out;
    const int32_t tp = peers->tp_size;
    const int32_t r  = peers->rank;
    const int32_t p1 = peers->peer1;
    const int32_t p2 = (tp >= 4) ? peers->peer2 : r;
    const int32_t p3 = (tp >= 8) ? peers->peer3 : r;

    const int32_t base_mode      = sybila::xgmi_topo_base_mode(peers->topo_mode);
    const bool    is_host_staged = sybila::xgmi_topo_is_host_staged(peers->topo_mode);
    out.is_host_staged = is_host_staged;

    // Fastpath #1 (O(1), 0 mutex, 0 HIP/KFD calls!):
    // When GpuContext pre-resolved topo_mode with kXgmiTopoHasCubeCoord, all devices are distinct
    // (max_ranks_per_gpu == 1) and the exact topology + cube coord are encoded in peers->topo_mode!
    if ((peers->topo_mode & sybila::kXgmiTopoHasCubeCoord) != 0) {
        out.cube_coord_ok = true;
        out.cube_coord    = (peers->topo_mode >> sybila::kXgmiTopoCoordShift) & sybila::kXgmiTopoCoordMask;
        const int env_tree = host_env_direct_tree();
        if (base_mode != sybila::kXgmiTopoAuto &&
            base_mode != sybila::kXgmiTopoForceTree4 &&
            !(env_tree == 1 && tp == 4 &&
              base_mode != sybila::kXgmiTopoTree4Hub &&
              base_mode != sybila::kXgmiTopoTree4Leaf)) {
            out.max_ranks_per_gpu = 1;
            if (is_host_staged || base_mode == sybila::kXgmiTopoButterfly || env_tree == 0) {
                out.use_tree4    = false;
                out.is_full_mesh = false;
            } else if (tp == 4 && base_mode == sybila::kXgmiTopoTree4Hub) {
                out.use_tree4    = true;
                out.is_tree4_hub = true;
            } else if (tp == 4 && base_mode == sybila::kXgmiTopoTree4Leaf) {
                out.use_tree4    = true;
                out.is_tree4_hub = false;
            } else if (base_mode == sybila::kXgmiTopoFullMesh) {
                out.use_tree4    = false;
                out.is_full_mesh = (tp >= 4);
            }
            return out;
        }
    } else if (tp == 2) {
        out.cube_coord_ok = true;
        out.cube_coord    = (r < p1) ? 0 : 1;
    } else if (tp == 4 && p1 == (r ^ 1) && p2 == (r ^ 2)) {
        out.cube_coord_ok = true;
        out.cube_coord    = r & 3;
    } else if (tp == 8 && p1 == (r ^ 1) && p2 == (r ^ 2)) {
        static constexpr int kTwistP3[8]    = {6, 5, 4, 7, 2, 1, 0, 3};
        static constexpr int kTwistCoord[8] = {0, 1, 2, 3, 6, 5, 4, 7};
        if (p3 == (r ^ 4)) {
            out.cube_coord_ok = true;
            out.cube_coord    = r & 7;
        } else if (p3 == kTwistP3[r]) {
            out.cube_coord_ok = true;
            out.cube_coord    = kTwistCoord[r];
        }
    }

    // Fastpath #2: lock-free thread_local 4-entry cache in front of global 16-slot cache
    // (eliminates cross-rank std::mutex contention even when callers omit kXgmiTopoHasCubeCoord!)
    struct TopoCacheSlot {
        const void* b0_0;
        const void* b0_last;
        int32_t     tp;
        int32_t     rank;
        int32_t     p1;
        int32_t     p2;
        int32_t     max_ranks_per_gpu;
        uint8_t     auto_tree4;
        uint8_t     auto_is_hub;
        uint8_t     forced_is_hub;
        uint8_t     auto_full_mesh;
        uint8_t     host_staged;
    };
    static constexpr int kTlsSlots = 4;
    static constexpr int kSlots    = 16;
    thread_local TopoCacheSlot t_slots[kTlsSlots] = {};
    thread_local int           t_next             = 0;
    static std::mutex          g_mu;
    static TopoCacheSlot       g_slots[kSlots]    = {};
    static int                 g_next             = 0;

    const void*   k_b0 = peers->b0[0];
    const void*   k_bl = (tp > 0 && tp <= 8) ? peers->b0[tp - 1] : nullptr;
    const uint8_t k_hs = is_host_staged ? 1u : 0u;

    int32_t cached_max_per_gpu = 1;
    bool cached_auto_tree4 = false, cached_auto_hub = false;
    bool cached_forced_hub = (r == 0 || p2 == 0);
    bool cached_full_mesh  = false;
    bool hit = false;

    if (k_b0 != nullptr) {
        for (int i = 0; i < kTlsSlots; ++i) {
            const auto& s = t_slots[i];
            if (s.tp == tp && s.rank == r && s.p1 == p1 && s.p2 == p2 &&
                s.b0_0 == k_b0 && s.b0_last == k_bl && s.host_staged == k_hs) {
                cached_max_per_gpu = s.max_ranks_per_gpu;
                cached_auto_tree4  = (s.auto_tree4 != 0);
                cached_auto_hub    = (s.auto_is_hub != 0);
                cached_forced_hub  = (s.forced_is_hub != 0);
                cached_full_mesh   = (s.auto_full_mesh != 0);
                hit = true;
                break;
            }
        }
    }

    if (!hit && k_b0 != nullptr) {
        std::lock_guard<std::mutex> lk(g_mu);
        for (int i = 0; i < kSlots; ++i) {
            const auto& s = g_slots[i];
            if (s.tp == tp && s.rank == r && s.p1 == p1 && s.p2 == p2 &&
                s.b0_0 == k_b0 && s.b0_last == k_bl && s.host_staged == k_hs) {
                cached_max_per_gpu = s.max_ranks_per_gpu;
                cached_auto_tree4  = (s.auto_tree4 != 0);
                cached_auto_hub    = (s.auto_is_hub != 0);
                cached_forced_hub  = (s.forced_is_hub != 0);
                cached_full_mesh   = (s.auto_full_mesh != 0);
                t_slots[t_next]    = s;
                t_next             = (t_next + 1) % kTlsSlots;
                hit = true;
                break;
            }
        }
    }

    if (!hit && k_b0 != nullptr && tp >= 2 && tp <= 8) {
        int devs[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        bool all_ok = true;
        for (int i = 0; i < tp; ++i) {
            hipPointerAttribute_t attr{};
            if (peers->b0[i] == nullptr || hipPointerGetAttributes(&attr, peers->b0[i]) != hipSuccess) {
                all_ok = false;
                break;
            }
            devs[i] = attr.device;
        }
        if (all_ok) {
            cached_max_per_gpu = 1;
            for (int i = 0; i < tp; ++i) {
                int cnt = 0;
                for (int j = 0; j < tp; ++j) if (devs[j] == devs[i]) ++cnt;
                if (cnt > cached_max_per_gpu) cached_max_per_gpu = cnt;
            }
            if (!is_host_staged && cached_max_per_gpu == 1 && tp == 4) {
                const int other = 6 - r - p1 - p2;
                if (other >= 0 && other < 4 && other != r && other != p1 && other != p2) {
                    bool d_mine = false, d_sib = false;
                    const int64_t c_mine = host_pair_link_cost(devs[r], devs[p2], d_mine);
                    const int64_t c_sib  = host_pair_link_cost(devs[p1], devs[other], d_sib);
                    if (c_mine < c_sib) {
                        cached_auto_tree4 = true;
                        cached_auto_hub   = true;
                        cached_forced_hub = true;
                    } else if (c_sib < c_mine) {
                        cached_auto_tree4 = true;
                        cached_auto_hub   = false;
                        cached_forced_hub = false;
                    } else {
                        cached_auto_tree4 = false;
                        cached_auto_hub   = false;
                        cached_forced_hub = (r == 0 || p2 == 0);
                    }
                    bool fm = true;
                    for (int i = 0; i < 4 && fm; ++i) {
                        for (int j = i + 1; j < 4; ++j) {
                            bool dir = false;
                            (void)host_pair_link_cost(devs[i], devs[j], dir);
                            if (!dir) { fm = false; break; }
                        }
                    }
                    cached_full_mesh = fm;
                }
            } else if (!is_host_staged && cached_max_per_gpu == 1 && tp == 8 && base_mode == sybila::kXgmiTopoAuto) {
                bool fm = true;
                for (int i = 0; i < 8 && fm; ++i) {
                    for (int j = i + 1; j < 8; ++j) {
                        bool dir = false;
                        (void)host_pair_link_cost(devs[i], devs[j], dir);
                        if (!dir) { fm = false; break; }
                    }
                }
                cached_full_mesh = fm;
            }
        }
        const TopoCacheSlot entry{
            k_b0, k_bl, tp, r, p1, p2, cached_max_per_gpu,
            uint8_t(cached_auto_tree4 ? 1 : 0),
            uint8_t(cached_auto_hub ? 1 : 0),
            uint8_t(cached_forced_hub ? 1 : 0),
            uint8_t(cached_full_mesh ? 1 : 0),
            k_hs
        };
        t_slots[t_next] = entry;
        t_next          = (t_next + 1) % kTlsSlots;
        std::lock_guard<std::mutex> lk(g_mu);
        g_slots[g_next] = entry;
        g_next = (g_next + 1) % kSlots;
    }

    out.max_ranks_per_gpu = cached_max_per_gpu;
    const int env_tree = host_env_direct_tree();

    if (is_host_staged || base_mode == sybila::kXgmiTopoButterfly || env_tree == 0) {
        out.use_tree4    = false;
        out.is_full_mesh = false;
    } else if (tp == 4 && base_mode == sybila::kXgmiTopoTree4Hub) {
        out.use_tree4    = true;
        out.is_tree4_hub = true;
    } else if (tp == 4 && base_mode == sybila::kXgmiTopoTree4Leaf) {
        out.use_tree4    = true;
        out.is_tree4_hub = false;
    } else if (base_mode == sybila::kXgmiTopoFullMesh) {
        out.use_tree4    = false;
        out.is_full_mesh = (tp >= 4 && cached_max_per_gpu == 1);
    } else if (tp == 4 && (base_mode == sybila::kXgmiTopoForceTree4 || env_tree == 1)) {
        out.use_tree4    = true;
        out.is_tree4_hub = cached_forced_hub;
    } else {
        out.use_tree4    = (tp == 4 && cached_auto_tree4);
        out.is_tree4_hub = cached_auto_hub;
        out.is_full_mesh = (tp >= 4 && cached_max_per_gpu == 1 && cached_full_mesh);
    }
    return out;
}

static inline unsigned host_select_pf_grid(const ResolvedXgmiTopo& topo, int32_t tp, unsigned desired) {
    if (topo.max_ranks_per_gpu > 1) {
        const unsigned safe_cap = (32u / static_cast<unsigned>(topo.max_ranks_per_gpu) > 0u)
            ? (32u / static_cast<unsigned>(topo.max_ranks_per_gpu))
            : 1u;
        return (desired > safe_cap) ? safe_cap : desired;
    }
    (void)tp;
    return desired;
}

// ============================================================================
// Payload Load/Store Helpers
// ============================================================================
__device__ __forceinline__ void load_local_8(
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const void* __restrict__ extra_bf16, int32_t add_extra,
    int64_t tok_elem_base, int64_t tid, float out[8]
) {
    if (in_is_f32) {
        const float4* pf = reinterpret_cast<const float4*>(static_cast<const float*>(partial_in) + tok_elem_base);
        const float4 a = pf[tid * 2], b = pf[tid * 2 + 1];
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    } else {
        const uint4* pb = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + tok_elem_base);
        unpack_u4_bf16_to_f32(pb[tid], out);
    }
    if (add_extra && extra_bf16 != nullptr) {
        const uint4* eb = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(extra_bf16) + tok_elem_base);
        float ex[8];
        unpack_u4_bf16_to_f32(eb[tid], ex);
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] += ex[i];
    }
}

__device__ __forceinline__ void store_f32_8_uc(float* __restrict__ dst, int64_t base, int64_t tid, const float in[8]) {
    float4* df = reinterpret_cast<float4*>(dst + base);
    glc_slc_store_f4(&df[tid * 2],     make_float4(in[0], in[1], in[2], in[3]));
    glc_slc_store_f4(&df[tid * 2 + 1], make_float4(in[4], in[5], in[6], in[7]));
}

__device__ __forceinline__ void load_f32_8_glc(const float* __restrict__ src, int64_t base, int64_t tid, float out[8]) {
    const float4* sf = reinterpret_cast<const float4*>(src + base);
    const float4 a = glc_load_f4(&sf[tid * 2]);
    const float4 b = glc_load_f4(&sf[tid * 2 + 1]);
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}

__device__ __forceinline__ void load_latent_12_f32(const float* __restrict__ src, int64_t base, int lane, float out[12]) {
    const float4* sf = reinterpret_cast<const float4*>(src + base);
    const float4 a = sf[lane * 3 + 0], b = sf[lane * 3 + 1], c = sf[lane * 3 + 2];
    out[0] = a.x; out[1] = a.y; out[2]  = a.z; out[3]  = a.w;
    out[4] = b.x; out[5] = b.y; out[6]  = b.z; out[7]  = b.w;
    out[8] = c.x; out[9] = c.y; out[10] = c.z; out[11] = c.w;
}

__device__ __forceinline__ void store_f32_12_uc(float* __restrict__ dst, int64_t base, int lane, const float in[12]) {
    float4* df = reinterpret_cast<float4*>(dst + base);
    glc_slc_store_f4(&df[lane * 3 + 0], make_float4(in[0], in[1], in[2],  in[3]));
    glc_slc_store_f4(&df[lane * 3 + 1], make_float4(in[4], in[5], in[6],  in[7]));
    glc_slc_store_f4(&df[lane * 3 + 2], make_float4(in[8], in[9], in[10], in[11]));
}

__device__ __forceinline__ void load_f32_12_glc(const float* __restrict__ src, int64_t base, int lane, float out[12]) {
    const float4* sf = reinterpret_cast<const float4*>(src + base);
    const float4 a = glc_load_f4(&sf[lane * 3 + 0]);
    const float4 b = glc_load_f4(&sf[lane * 3 + 1]);
    const float4 c = glc_load_f4(&sf[lane * 3 + 2]);
    out[0] = a.x; out[1] = a.y; out[2]  = a.z; out[3]  = a.w;
    out[4] = b.x; out[5] = b.y; out[6]  = b.z; out[7]  = b.w;
    out[8] = c.x; out[9] = c.y; out[10] = c.z; out[11] = c.w;
}

__device__ __forceinline__ void load_bf16_12(const uint16_t* __restrict__ src, int lane, float out[12]) {
    const uint2* p = reinterpret_cast<const uint2*>(src);
    const uint2 a = p[lane * 3 + 0], b = p[lane * 3 + 1], c = p[lane * 3 + 2];
    out[0]  = bf16_to_f32(uint16_t(a.x & 0xFFFFu)); out[1]  = bf16_to_f32(uint16_t(a.x >> 16));
    out[2]  = bf16_to_f32(uint16_t(a.y & 0xFFFFu)); out[3]  = bf16_to_f32(uint16_t(a.y >> 16));
    out[4]  = bf16_to_f32(uint16_t(b.x & 0xFFFFu)); out[5]  = bf16_to_f32(uint16_t(b.x >> 16));
    out[6]  = bf16_to_f32(uint16_t(b.y & 0xFFFFu)); out[7]  = bf16_to_f32(uint16_t(b.y >> 16));
    out[8]  = bf16_to_f32(uint16_t(c.x & 0xFFFFu)); out[9]  = bf16_to_f32(uint16_t(c.x >> 16));
    out[10] = bf16_to_f32(uint16_t(c.y & 0xFFFFu)); out[11] = bf16_to_f32(uint16_t(c.y >> 16));
}

__device__ __forceinline__ void store_bf16_12(uint16_t* __restrict__ dst, int lane, const float in[12]) {
    uint2* p = reinterpret_cast<uint2*>(dst);
    p[lane * 3 + 0] = make_uint2(f32x2_to_bf16x2_rne(in[0], in[1]),  f32x2_to_bf16x2_rne(in[2], in[3]));
    p[lane * 3 + 1] = make_uint2(f32x2_to_bf16x2_rne(in[4], in[5]),  f32x2_to_bf16x2_rne(in[6], in[7]));
    p[lane * 3 + 2] = make_uint2(f32x2_to_bf16x2_rne(in[8], in[9]),  f32x2_to_bf16x2_rne(in[10], in[11]));
}

__device__ __forceinline__ void load_read_factors(const uint16_t* __restrict__ read_logit, float f[3]) {
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        f[s] = bf16_to_f32(f32_to_bf16_rne(sigmoid_f32(bf16_to_f32(read_logit[s]))));
    }
}

__device__ __forceinline__ void load_write_ret_factors(
    const uint16_t* __restrict__ write_logit,
    const uint16_t* __restrict__ retention_logit,
    float max_forget, float w[3], float ret[3]
) {
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        w[s]   = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[s]));
        ret[s] = fmaf(-max_forget, sigmoid_f32(-bf16_to_f32(retention_logit[s])), 1.0f);
    }
}

// ============================================================================
// Multi-CTA Prefill Synchronization Helpers (64-bit wrap-free, s_waitcnt vmcnt(0)!)
// ============================================================================
template <int TP_SIZE>
__device__ __forceinline__ void xgmi_pf_signal_all_free(
    uint64_t* p1_flags, uint64_t* p2_flags, uint64_t* p3_flags, uint64_t target,
    bool host_staged = false
) {
    xgmi_signal_uc64(&p1_flags[kU64PfFree0], target, host_staged);
    if constexpr (TP_SIZE >= 4) xgmi_signal_uc64(&p2_flags[kU64PfFree1], target, host_staged);
    if constexpr (TP_SIZE >= 8) xgmi_signal_uc64(&p3_flags[kU64PfFree2], target, host_staged);
}

template <int TP_SIZE>
__device__ __forceinline__ void xgmi_pf_wait_all_free(
    const uint64_t* local_flags, uint64_t target, bool host_staged = false
) {
    xgmi_wait_ge_sleep64(&local_flags[kU64PfFree0], target, host_staged);
    if constexpr (TP_SIZE >= 4) xgmi_wait_ge_sleep64(&local_flags[kU64PfFree1], target, host_staged);
    if constexpr (TP_SIZE >= 8) xgmi_wait_ge_sleep64(&local_flags[kU64PfFree2], target, host_staged);
}

template <int TP_SIZE>
__device__ __forceinline__ void xgmi_pf_entry_barrier(
    uint64_t* local_flags, uint64_t* p1_flags, uint64_t* p2_flags, uint64_t* p3_flags,
    uint64_t seq, uint32_t num_ctas, bool host_staged = false
) {
    const uint64_t wake_target = seq * 8ULL + 0ULL;
    if (threadIdx.x == 0) {
        uint32_t arr = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64PfArr), 1u,
                                              __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (arr == num_ctas) {
            __hip_atomic_store(u32_ptr(local_flags, kU64PfArr), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t enter_val = seq * 2ULL - 1ULL;
            xgmi_pf_signal_all_free<TP_SIZE>(p1_flags, p2_flags, p3_flags, enter_val, host_staged);
            xgmi_pf_wait_all_free<TP_SIZE>(local_flags, enter_val, host_staged);
            __hip_atomic_store(&local_flags[kU64PfWake], wake_target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(&local_flags[kU64PfWake], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < wake_target) {
                asm volatile("s_sleep 1" ::: "memory");
            }
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void xgmi_pf_hop_barrier(
    uint64_t* local_flags, uint64_t* peer_flags, int u64_data_off,
    uint64_t seq, uint64_t phase_idx, uint32_t num_ctas, bool host_staged = false
) {
    wave_drain_vmcnt();
    __syncthreads();
    const uint64_t wake_target = seq * 8ULL + phase_idx;
    if (threadIdx.x == 0) {
        uint32_t arr = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64PfArr), 1u,
                                              __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (arr == num_ctas) {
            __hip_atomic_store(u32_ptr(local_flags, kU64PfArr), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            xgmi_signal_uc64(&peer_flags[u64_data_off], seq, host_staged);
            xgmi_wait_ge_uc64(&local_flags[u64_data_off], seq, host_staged);
            __hip_atomic_store(&local_flags[kU64PfWake], wake_target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(&local_flags[kU64PfWake], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < wake_target) {
                asm volatile("s_sleep 1" ::: "memory");
            }
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
}

// 100% 1-hop Tree4 entry & exit barriers (Leaves talk ONLY to Hub via P1; Hubs talk via P2 -> 0 3-hop links!)
template <bool IS_HUB>
__device__ __forceinline__ void xgmi_pf_tree4_entry_barrier(
    uint64_t* local_flags, uint64_t* p1_flags, uint64_t* p2_flags,
    uint64_t seq, uint32_t num_ctas
) {
    const uint64_t wake_target = seq * 8ULL + 0ULL;
    if (threadIdx.x == 0) {
        uint32_t arr = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64PfArr), 1u,
                                              __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (arr == num_ctas) {
            __hip_atomic_store(u32_ptr(local_flags, kU64PfArr), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t enter_val = seq * 2ULL - 1ULL;
            if constexpr (!IS_HUB) {
                xgmi_signal_uc64(&p1_flags[kU64PfFree0], enter_val);
                xgmi_wait_ge_uc64(&local_flags[kU64PfFree2], enter_val);
            } else {
                xgmi_wait_ge_uc64(&local_flags[kU64PfFree0], enter_val);
                xgmi_signal_uc64(&p2_flags[kU64PfFree1], enter_val);
                xgmi_wait_ge_uc64(&local_flags[kU64PfFree1], enter_val);
                xgmi_signal_uc64(&p1_flags[kU64PfFree2], enter_val);
            }
            __hip_atomic_store(&local_flags[kU64PfWake], wake_target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(&local_flags[kU64PfWake], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < wake_target) {
                asm volatile("s_sleep 1" ::: "memory");
            }
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
}

template <bool IS_HUB>
__device__ __forceinline__ void xgmi_pf_tree4_exit_barrier(
    uint64_t* local_flags, uint64_t* p1_flags, uint64_t* p2_flags,
    uint64_t* seq_counter_dev, uint64_t seq_final, uint32_t num_ctas
) {
    wave_drain_vmcnt();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t arr = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64PfArr), 1u,
                                              __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (arr == num_ctas) {
            __hip_atomic_store(u32_ptr(local_flags, kU64PfArr), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t exit_val = seq_final * 2ULL;
            if constexpr (!IS_HUB) {
                xgmi_signal_uc64(&p1_flags[kU64PfFree0], exit_val);
                xgmi_wait_ge_uc64(&local_flags[kU64PfFree2], exit_val);
            } else {
                xgmi_wait_ge_uc64(&local_flags[kU64PfFree0], exit_val);
                xgmi_signal_uc64(&p2_flags[kU64PfFree1], exit_val);
                xgmi_wait_ge_uc64(&local_flags[kU64PfFree1], exit_val);
                xgmi_signal_uc64(&p1_flags[kU64PfFree2], exit_val);
            }
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq_final, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev != nullptr) {
                __hip_atomic_store(seq_counter_dev, seq_final, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

__device__ __forceinline__ void xgmi_pf_signal_only(
    uint64_t* local_flags, uint64_t* sig_peer_flags, int u64_sig_off,
    uint64_t seq, uint64_t phase_idx, uint32_t num_ctas
) {
    wave_drain_vmcnt();
    __syncthreads();
    const uint64_t wake_target = seq * 8ULL + phase_idx;
    if (threadIdx.x == 0) {
        uint32_t arr = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64PfArr), 1u,
                                              __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (arr == num_ctas) {
            __hip_atomic_store(u32_ptr(local_flags, kU64PfArr), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            xgmi_signal_uc64(&sig_peer_flags[u64_sig_off], seq);
            __hip_atomic_store(&local_flags[kU64PfWake], wake_target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(&local_flags[kU64PfWake], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < wake_target) {
                asm volatile("s_sleep 1" ::: "memory");
            }
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void xgmi_pf_wait_only(
    uint64_t* local_flags, int u64_wait_off,
    uint64_t seq, uint64_t phase_idx, uint32_t num_ctas
) {
    __syncthreads();
    const uint64_t wake_target = seq * 8ULL + phase_idx;
    if (threadIdx.x == 0) {
        uint32_t arr = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64PfArr), 1u,
                                              __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (arr == num_ctas) {
            __hip_atomic_store(u32_ptr(local_flags, kU64PfArr), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            xgmi_wait_ge_sleep64(&local_flags[u64_wait_off], seq);
            __hip_atomic_store(&local_flags[kU64PfWake], wake_target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(&local_flags[kU64PfWake], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < wake_target) {
                asm volatile("s_sleep 1" ::: "memory");
            }
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void xgmi_pf_signal_then_wait_diff(
    uint64_t* local_flags, uint64_t* sig_peer_flags, int u64_sig_off, int u64_wait_off,
    uint64_t seq, uint64_t phase_idx, uint32_t num_ctas
) {
    wave_drain_vmcnt();
    __syncthreads();
    const uint64_t wake_target = seq * 8ULL + phase_idx;
    if (threadIdx.x == 0) {
        uint32_t arr = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64PfArr), 1u,
                                              __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (arr == num_ctas) {
            __hip_atomic_store(u32_ptr(local_flags, kU64PfArr), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            xgmi_signal_uc64(&sig_peer_flags[u64_sig_off], seq);
            xgmi_wait_ge_sleep64(&local_flags[u64_wait_off], seq);
            __hip_atomic_store(&local_flags[kU64PfWake], wake_target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(&local_flags[kU64PfWake], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < wake_target) {
                asm volatile("s_sleep 1" ::: "memory");
            }
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
}

template <int TP_SIZE>
__device__ __forceinline__ void xgmi_pf_exit_barrier(
    uint64_t* local_flags, uint64_t* p1_flags, uint64_t* p2_flags, uint64_t* p3_flags,
    uint64_t* seq_counter_dev, uint64_t seq, uint32_t num_ctas, bool host_staged = false
) {
    wave_drain_vmcnt();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t arr = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64PfArr), 1u,
                                              __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (arr == num_ctas) {
            __hip_atomic_store(u32_ptr(local_flags, kU64PfArr), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t exit_val = seq * 2ULL;
            xgmi_pf_signal_all_free<TP_SIZE>(p1_flags, p2_flags, p3_flags, exit_val, host_staged);
            xgmi_pf_wait_all_free<TP_SIZE>(local_flags, exit_val, host_staged);
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev != nullptr) {
                __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// ============================================================================
// 1. Standalone Wait-Free UVA P2P Hypercube Barrier (TP2/4/8, flags[256..319])
//    1x buffer_wbl2 on Hop-0 release, quiet s_sleep 1 polls, L1-only acquire
//    (ZERO destructive buffer_invl2 -> preserves MI250's 8 MB L2 cache!)
// ============================================================================
template <int TP_SIZE>
__global__ __launch_bounds__(64)
void xgmi_barrier_kernel(
    uint64_t* __restrict__ local_flags,
    uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,
    uint64_t* __restrict__ p3_flags,
    int32_t                host_staged_i
) {
    if (threadIdx.x != 0) return;

    const bool hs = (host_staged_i != 0);
    const uint64_t seq =
        __hip_atomic_load(&local_flags[kU64BarSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    wave_drain_vmcnt();
    xgmi_signal_sys_rel64(&p1_flags[kU64Bar0], seq);
    xgmi_wait_ge_uc64(&local_flags[kU64Bar0], seq, hs);

    if constexpr (TP_SIZE >= 4) {
        xgmi_signal_uc64(&p2_flags[kU64Bar1], seq, hs);
        xgmi_wait_ge_uc64(&local_flags[kU64Bar1], seq, hs);
    }
    if constexpr (TP_SIZE >= 8) {
        xgmi_signal_uc64(&p3_flags[kU64Bar2], seq, hs);
        xgmi_wait_ge_uc64(&local_flags[kU64Bar2], seq, hs);
    }

#if defined(__gfx90a__)
    if (hs) {
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    } else {
        asm volatile("buffer_wbinvl1_vol\n\ts_waitcnt vmcnt(0)" ::: "memory");
    }
#else
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
    __hip_atomic_store(&local_flags[kU64BarSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

// ============================================================================
// 2. General UVA xGMI AllReduce (768, 2048, 3072, 3840, 5120, 6144, 7168 & ANY!)
// ============================================================================
__global__ __launch_bounds__(256)
void allreduce_tp1_generic_kernel(
    const void*     __restrict__ partial_in,
    int32_t                      in_is_f32,
    const uint16_t* __restrict__ extra_bf16,
    uint16_t*       __restrict__ out_bf16,
    int64_t                      total_elems
) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + int64_t(threadIdx.x);
    if (idx >= total_elems) return;
    float v = in_is_f32 ? static_cast<const float*>(partial_in)[idx]
                        : bf16_to_f32(static_cast<const uint16_t*>(partial_in)[idx]);
    if (extra_bf16 != nullptr) v += bf16_to_f32(extra_bf16[idx]);
    out_bf16[idx] = f32_to_bf16_rne(v);
}

__device__ __forceinline__ uint4 add_extra_after_u4(uint4 ar_u4, uint4 ex_u4) {
    float a[8], e[8];
    unpack_u4_bf16_to_f32(ar_u4, a);
    unpack_u4_bf16_to_f32(ex_u4, e);
    #pragma unroll
    for (int i = 0; i < 8; ++i) a[i] += e[i];
    return pack_f32_to_u4_bf16(a);
}

// ============================================================================
// 2a. Ultra-Low-Latency Flat 1-RTT TP=2 Ring AllReduce (4 KB .. < 1 MiB)
//     - Uniform scalar seq load -> ONLY 2 __syncthreads() total (0 LDS broadcast!)
//     - Register-resident (0 reloads of partial_in!), <= 48 VGPRs, 0 spills!
//     - SINGLE_CTA=true for <= 16 KB (4 KB / 10 KB / 16 KB): 0 kU64LocalDone atomic
//       + overlapped kU64GlobalSeq store hidden behind reduce & out_bf16 write!
//     - 128B-isolated per-CTA flags (bid*16 for <=12 CTAs) inside [0..191]!
//     - Works on ANY (T, dim) shape (both T=8x5120 and T=1x40960 hit 1-RTT!)
// ============================================================================
template <bool SINGLE_CTA, int PASSES, bool BF16_HOP0>
__global__ __launch_bounds__(256)
void xgmi_ar_tp2_flat_ring_reg_kernel(
    float* __restrict__ local_b0, float* __restrict__ p1_b0,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask,
    int64_t ring_slot_floats, int64_t total_u4,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    uint4* __restrict__ out_bf16
) {
    const int bid = SINGLE_CTA ? 0 : int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const bool hs  = (lt_mask & kLtHostStaged) != 0u;
    const bool lt1 = (lt_mask & 1u) != 0u;

    // Uniform scalar load across all waves -> eliminates barrier #1 completely!
    const uint64_t seq =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    const int64_t ring_base_f = int64_t(seq & 7ULL) * ring_slot_floats;
    const int64_t cta_u4_base = SINGLE_CTA ? 0LL : (int64_t(bid) * int64_t(PASSES * 256));

    uint4 raw_bf16[PASSES];
    float v[BF16_HOP0 ? 1 : PASSES][8];
    (void)raw_bf16;
    (void)v;

    if constexpr (BF16_HOP0) {
        const uint4* src_u4 = reinterpret_cast<const uint4*>(partial_in);
        uint4*       dst_u4 = reinterpret_cast<uint4*>(p1_b0 + ring_base_f);
        #pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const int64_t idx8 = cta_u4_base + int64_t(p * 256 + tid);
            if (idx8 < total_u4) {
                raw_bf16[p] = src_u4[idx8];
                glc_slc_store_u4(&dst_u4[idx8], raw_bf16[p]);
            }
        }
    } else {
        #pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const int64_t idx8 = cta_u4_base + int64_t(p * 256 + tid);
            if (idx8 < total_u4) {
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, 0LL, idx8, v[p]);
                store_f32_8_uc(p1_b0, ring_base_f, idx8, v[p]);
            }
        }
    }

    wave_drain_vmcnt();
    __syncthreads();
    const int fslot = SINGLE_CTA ? 0 : ((gridDim.x <= 12u) ? (bid << 4) : (bid << 3));
    if (tid == 0) {
        xgmi_signal_uc64(&p1_flags[kU64Data0 + fslot], seq, hs);
        xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fslot], seq, hs);
    }
    __syncthreads();

    if constexpr (SINGLE_CTA) {
        if (tid == 0) {
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    const bool extra_after = (!extra_before_ar && extra_bf16 != nullptr);
    const uint4* ex_u4     = reinterpret_cast<const uint4*>(extra_bf16);

    if constexpr (BF16_HOP0) {
        const uint4* peer_u4 = reinterpret_cast<const uint4*>(local_b0 + ring_base_f);
        uint4 p_reg[PASSES];
        #pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const int64_t idx8 = cta_u4_base + int64_t(p * 256 + tid);
            if (idx8 < total_u4) p_reg[p] = glc_load_u4(&peer_u4[idx8]);
        }
        #pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const int64_t idx8 = cta_u4_base + int64_t(p * 256 + tid);
            if (idx8 < total_u4) {
                float mv[8], pv[8];
                unpack_u4_bf16_to_f32(raw_bf16[p], mv);
                unpack_u4_bf16_to_f32(p_reg[p], pv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) mv[i] = det_add(mv[i], pv[i], lt1);
                uint4 ar_u4 = pack_f32_to_u4_bf16(mv);
                if (extra_after) ar_u4 = add_extra_after_u4(ar_u4, ex_u4[idx8]);
                out_bf16[idx8] = ar_u4;
            }
        }
    } else {
        #pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const int64_t idx8 = cta_u4_base + int64_t(p * 256 + tid);
            if (idx8 < total_u4) {
                float pv[8];
                load_f32_8_glc(local_b0, ring_base_f, idx8, pv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[p][i] = det_add(v[p][i], pv[i], lt1);
                uint4 ar_u4 = pack_f32_to_u4_bf16(v[p]);
                if (extra_after) ar_u4 = add_extra_after_u4(ar_u4, ex_u4[idx8]);
                out_bf16[idx8] = ar_u4;
            }
        }
    }

    if constexpr (!SINGLE_CTA) {
        if (tid == 0) {
            uint32_t done = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64LocalDone), 1u,
                                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (done == static_cast<uint32_t>(gridDim.x)) {
                __hip_atomic_store(u32_ptr(local_flags, kU64LocalDone), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

template <bool BF16_HOP0>
__global__ __launch_bounds__(256)
void xgmi_ar_tp2_flat_ring_stream_kernel(
    float* __restrict__ local_b0, float* __restrict__ p1_b0,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask,
    int64_t ring_slot_floats, int64_t total_u4,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    uint4* __restrict__ out_bf16
) {
    const int bid   = int(blockIdx.x);
    const int nctas = int(gridDim.x);
    const int tid   = int(threadIdx.x);
    const bool hs   = (lt_mask & kLtHostStaged) != 0u;
    const bool lt1  = (lt_mask & 1u) != 0u;

    const uint64_t seq =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    const int64_t ring_base_f = int64_t(seq & 7ULL) * ring_slot_floats;
    const int64_t lo8 = (int64_t(bid) * total_u4) / nctas;
    const int64_t hi8 = (int64_t(bid + 1) * total_u4) / nctas;

    if constexpr (BF16_HOP0) {
        const uint4* src_u4 = reinterpret_cast<const uint4*>(partial_in);
        uint4*       dst_u4 = reinterpret_cast<uint4*>(p1_b0 + ring_base_f);
        int64_t i = lo8 + tid;
        for (; i + 3 * 256 < hi8; i += 4 * 256) {
            const uint4 a0 = src_u4[i + 0 * 256];
            const uint4 a1 = src_u4[i + 1 * 256];
            const uint4 a2 = src_u4[i + 2 * 256];
            const uint4 a3 = src_u4[i + 3 * 256];
            glc_slc_store_u4(&dst_u4[i + 0 * 256], a0);
            glc_slc_store_u4(&dst_u4[i + 1 * 256], a1);
            glc_slc_store_u4(&dst_u4[i + 2 * 256], a2);
            glc_slc_store_u4(&dst_u4[i + 3 * 256], a3);
        }
        for (; i < hi8; i += 256) {
            glc_slc_store_u4(&dst_u4[i], src_u4[i]);
        }
    } else {
        for (int64_t i = lo8 + tid; i < hi8; i += 256) {
            float v[8];
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, 0LL, i, v);
            store_f32_8_uc(p1_b0, ring_base_f, i, v);
        }
    }

    wave_drain_vmcnt();
    __syncthreads();
    const int fslot = (gridDim.x <= 12u) ? (bid << 4) : (bid << 3);
    if (tid == 0) {
        xgmi_signal_uc64(&p1_flags[kU64Data0 + fslot], seq, hs);
        xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fslot], seq, hs);
    }
    __syncthreads();

    const bool extra_after = (!extra_before_ar && extra_bf16 != nullptr);
    const uint4* ex_u4     = reinterpret_cast<const uint4*>(extra_bf16);

    if constexpr (BF16_HOP0) {
        const uint4* src_u4  = reinterpret_cast<const uint4*>(partial_in);
        const uint4* peer_u4 = reinterpret_cast<const uint4*>(local_b0 + ring_base_f);
        int64_t i = lo8 + tid;
        for (; i + 256 < hi8; i += 2 * 256) {
            const uint4 m0 = src_u4[i], m1 = src_u4[i + 256];
            const uint4 p0 = glc_load_u4(&peer_u4[i]), p1 = glc_load_u4(&peer_u4[i + 256]);
            float mv0[8], pv0[8], mv1[8], pv1[8];
            unpack_u4_bf16_to_f32(m0, mv0); unpack_u4_bf16_to_f32(p0, pv0);
            #pragma unroll
            for (int k = 0; k < 8; ++k) mv0[k] = det_add(mv0[k], pv0[k], lt1);
            uint4 o0 = pack_f32_to_u4_bf16(mv0);
            if (extra_after) o0 = add_extra_after_u4(o0, ex_u4[i]);
            out_bf16[i] = o0;

            unpack_u4_bf16_to_f32(m1, mv1); unpack_u4_bf16_to_f32(p1, pv1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) mv1[k] = det_add(mv1[k], pv1[k], lt1);
            uint4 o1 = pack_f32_to_u4_bf16(mv1);
            if (extra_after) o1 = add_extra_after_u4(o1, ex_u4[i + 256]);
            out_bf16[i + 256] = o1;
        }
        for (; i < hi8; i += 256) {
            float mv[8], pv[8];
            unpack_u4_bf16_to_f32(src_u4[i], mv);
            unpack_u4_bf16_to_f32(glc_load_u4(&peer_u4[i]), pv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) mv[k] = det_add(mv[k], pv[k], lt1);
            uint4 o = pack_f32_to_u4_bf16(mv);
            if (extra_after) o = add_extra_after_u4(o, ex_u4[i]);
            out_bf16[i] = o;
        }
    } else {
        for (int64_t i = lo8 + tid; i < hi8; i += 256) {
            float mv[8], pv[8];
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, 0LL, i, mv);
            load_f32_8_glc(local_b0, ring_base_f, i, pv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) mv[k] = det_add(mv[k], pv[k], lt1);
            uint4 o = pack_f32_to_u4_bf16(mv);
            if (extra_after) o = add_extra_after_u4(o, ex_u4[i]);
            out_bf16[i] = o;
        }
    }

    if (tid == 0) {
        uint32_t done = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64LocalDone), 1u,
                                               __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (done == static_cast<uint32_t>(gridDim.x)) {
            __hip_atomic_store(u32_ptr(local_flags, kU64LocalDone), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// 1-CTA/token Ring AllReduce for dim=768 (64 thr * 12 = 768, lossless BF16_HOP0!)
template <int TP_SIZE, bool SINGLE_TOK, bool BF16_HOP0>
__global__ __launch_bounds__(64)
void xgmi_ar_decode_768_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask,
    int64_t ring_dim,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    uint16_t* __restrict__ out_bf16
) {
    const int bid   = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int fslot = SINGLE_TOK ? 0 : cta_flag_slot(bid);
    const int lane  = int(threadIdx.x);
    const bool hs   = (lt_mask & kLtHostStaged) != 0u;
    const uint64_t seq =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    float v[12];
    const int64_t tok_base = int64_t(bid) * 768LL;
    if (in_is_f32) {
        load_latent_12_f32(static_cast<const float*>(partial_in), tok_base, lane, v);
    } else {
        load_bf16_12(static_cast<const uint16_t*>(partial_in) + tok_base, lane, v);
    }
    if (extra_before_ar && extra_bf16 != nullptr) {
        float ex[12];
        load_bf16_12(extra_bf16 + tok_base, lane, ex);
        #pragma unroll
        for (int i = 0; i < 12; ++i) v[i] += ex[i];
    }

    const int64_t ring_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid) * ring_dim;

    if constexpr (BF16_HOP0) {
        store_raw_bf16_12_uc(reinterpret_cast<uint16_t*>(p1_b0 + ring_base),
                             static_cast<const uint16_t*>(partial_in) + tok_base, lane);
    } else {
        store_f32_12_uc(p1_b0, ring_base, lane, v);
    }
    wave_drain_vmcnt();
    if (lane == 0) { xgmi_signal_uc64(&p1_flags[kU64Data0 + fslot], seq, hs); xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fslot], seq, hs); }
    __builtin_amdgcn_wave_barrier();
    {
        float pv[12];
        if constexpr (BF16_HOP0) {
            load_bf16_12_glc(reinterpret_cast<const uint16_t*>(local_b0 + ring_base), lane, pv);
        } else {
            load_f32_12_glc(local_b0, ring_base, lane, pv);
        }
        const bool lt1 = (lt_mask & 1u) != 0u;
        #pragma unroll
        for (int i = 0; i < 12; ++i) v[i] = det_add(v[i], pv[i], lt1);
    }
    if constexpr (TP_SIZE >= 4) {
        store_f32_12_uc(p2_b1, ring_base, lane, v);
        wave_drain_vmcnt();
        if (lane == 0) { xgmi_signal_uc64(&p2_flags[kU64Data1 + fslot], seq, hs); xgmi_wait_ge_uc64(&local_flags[kU64Data1 + fslot], seq, hs); }
        __builtin_amdgcn_wave_barrier();
        float pv[12];
        load_f32_12_glc(local_b1, ring_base, lane, pv);
        const bool lt2 = (lt_mask & 2u) != 0u;
        #pragma unroll
        for (int i = 0; i < 12; ++i) v[i] = det_add(v[i], pv[i], lt2);
    }
    if constexpr (TP_SIZE >= 8) {
        store_f32_12_uc(p3_b2, ring_base, lane, v);
        wave_drain_vmcnt();
        if (lane == 0) { xgmi_signal_uc64(&p3_flags[kU64Data2 + fslot], seq, hs); xgmi_wait_ge_uc64(&local_flags[kU64Data2 + fslot], seq, hs); }
        __builtin_amdgcn_wave_barrier();
        float pv[12];
        load_f32_12_glc(local_b2, ring_base, lane, pv);
        const bool lt3 = (lt_mask & 4u) != 0u;
        #pragma unroll
        for (int i = 0; i < 12; ++i) v[i] = det_add(v[i], pv[i], lt3);
    }

    if constexpr (SINGLE_TOK) {
        if (lane == 0) {
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    if (!extra_before_ar && extra_bf16 != nullptr) {
        float ex[12];
        load_bf16_12(extra_bf16 + tok_base, lane, ex);
        #pragma unroll
        for (int i = 0; i < 12; ++i) v[i] = bf16_to_f32(f32_to_bf16_rne(v[i])) + ex[i];
    }
    store_bf16_12(out_bf16 + tok_base, lane, v);

    if constexpr (!SINGLE_TOK) {
        if (lane == 0) {
            uint32_t done = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64LocalDone), 1u,
                                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (done == static_cast<uint32_t>(gridDim.x)) {
                __hip_atomic_store(u32_ptr(local_flags, kU64LocalDone), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// 1-CTA/token Ring AllReduce for dims divisible by 8 (2048..7168, lossless BF16_HOP0 for ALL T!)
template <int TP_SIZE, bool SINGLE_TOK, int BLOCK_THR, int VEC_PASSES, bool BF16_HOP0>
__global__ __launch_bounds__(BLOCK_THR)
void xgmi_ar_decode_vec_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask,
    int32_t dim, int64_t ring_dim,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    uint4* __restrict__ out_bf16
) {
    const int bid   = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int fslot = SINGLE_TOK ? 0 : cta_flag_slot(bid);
    const int tid   = int(threadIdx.x);
    const int dim8  = dim >> 3;
    const bool hs   = (lt_mask & kLtHostStaged) != 0u;
    const uint64_t seq =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    const int64_t tok_base  = int64_t(bid) * dim;
    const int64_t ring_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid) * ring_dim;

    float v[VEC_PASSES][8];
    uint4 raw_bf16[VEC_PASSES];
    #pragma unroll
    for (int p = 0; p < VEC_PASSES; ++p) {
        const int idx8 = p * BLOCK_THR + tid;
        if (idx8 < dim8) {
            if constexpr (BF16_HOP0) {
                raw_bf16[p] = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + tok_base)[idx8];
                glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + ring_base) + idx8, raw_bf16[p]);
            } else {
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, tok_base, idx8, v[p]);
                store_f32_8_uc(p1_b0, ring_base, idx8, v[p]);
            }
        }
    }
    wave_drain_vmcnt();
    __syncthreads();
    if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data0 + fslot], seq, hs);
    if constexpr (BF16_HOP0) {
        #pragma unroll
        for (int p = 0; p < VEC_PASSES; ++p) {
            const int idx8 = p * BLOCK_THR + tid;
            if (idx8 < dim8) unpack_u4_bf16_to_f32(raw_bf16[p], v[p]);
        }
    }
    if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fslot], seq, hs);
    __syncthreads();
    {
        const bool lt1 = (lt_mask & 1u) != 0u;
        #pragma unroll
        for (int p = 0; p < VEC_PASSES; ++p) {
            const int idx8 = p * BLOCK_THR + tid;
            if (idx8 < dim8) {
                float pv[8];
                if constexpr (BF16_HOP0) {
                    unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + ring_base) + idx8), pv);
                } else {
                    load_f32_8_glc(local_b0, ring_base, idx8, pv);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[p][i] = det_add(v[p][i], pv[i], lt1);
            }
        }
    }
    if constexpr (TP_SIZE >= 4) {
        #pragma unroll
        for (int p = 0; p < VEC_PASSES; ++p) {
            const int idx8 = p * BLOCK_THR + tid;
            if (idx8 < dim8) store_f32_8_uc(p2_b1, ring_base, idx8, v[p]);
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) { xgmi_signal_uc64(&p2_flags[kU64Data1 + fslot], seq, hs); xgmi_wait_ge_uc64(&local_flags[kU64Data1 + fslot], seq, hs); }
        __syncthreads();
        const bool lt2 = (lt_mask & 2u) != 0u;
        #pragma unroll
        for (int p = 0; p < VEC_PASSES; ++p) {
            const int idx8 = p * BLOCK_THR + tid;
            if (idx8 < dim8) {
                float pv[8];
                load_f32_8_glc(local_b1, ring_base, idx8, pv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[p][i] = det_add(v[p][i], pv[i], lt2);
            }
        }
    }
    if constexpr (TP_SIZE >= 8) {
        #pragma unroll
        for (int p = 0; p < VEC_PASSES; ++p) {
            const int idx8 = p * BLOCK_THR + tid;
            if (idx8 < dim8) store_f32_8_uc(p3_b2, ring_base, idx8, v[p]);
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) { xgmi_signal_uc64(&p3_flags[kU64Data2 + fslot], seq, hs); xgmi_wait_ge_uc64(&local_flags[kU64Data2 + fslot], seq, hs); }
        __syncthreads();
        const bool lt3 = (lt_mask & 4u) != 0u;
        #pragma unroll
        for (int p = 0; p < VEC_PASSES; ++p) {
            const int idx8 = p * BLOCK_THR + tid;
            if (idx8 < dim8) {
                float pv[8];
                load_f32_8_glc(local_b2, ring_base, idx8, pv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[p][i] = det_add(v[p][i], pv[i], lt3);
            }
        }
    }

    if constexpr (SINGLE_TOK) {
        if (tid == 0) {
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    #pragma unroll
    for (int p = 0; p < VEC_PASSES; ++p) {
        const int idx8 = p * BLOCK_THR + tid;
        if (idx8 < dim8) {
            if (!extra_before_ar && extra_bf16 != nullptr) {
                const uint4* eb = reinterpret_cast<const uint4*>(extra_bf16 + tok_base);
                float ex[8];
                unpack_u4_bf16_to_f32(eb[idx8], ex);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[p][i] = bf16_to_f32(f32_to_bf16_rne(v[p][i])) + ex[i];
            }
            out_bf16[int64_t(bid) * dim8 + idx8] = pack_f32_to_u4_bf16(v[p]);
        }
    }

    if constexpr (!SINGLE_TOK) {
        if (tid == 0) {
            uint32_t done = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64LocalDone), 1u,
                                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (done == static_cast<uint32_t>(gridDim.x)) {
                __hip_atomic_store(u32_ptr(local_flags, kU64LocalDone), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// 1-Shot Direct All-to-All Push (1 RTT instead of log2(P) RTTs!) for FULL_MESH (MI300X / 4-GPU full mesh)
// Exact deterministic binary-tree reduction order -> 0-ULP bit-exact with Butterfly!
template <int TP_SIZE, bool SINGLE_TOK, int BLOCK_THR, int VEC_PASSES, bool BF16_HOP0>
__global__ __launch_bounds__(BLOCK_THR)
void xgmi_ar_decode_fullmesh_vec_kernel(
    PeerPtrTable8 tbl,
    int32_t my_rank,
    uint64_t* __restrict__ seq_counter_dev,
    int32_t dim, int64_t ring_dim,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    uint4* __restrict__ out_bf16
) {
    __shared__ uint64_t s_seq;
    const int bid  = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int dim8 = dim >> 3;
    uint64_t* local_flags = select_peer8(tbl.flags, my_rank);
    float*    local_b0    = static_cast<float*>(select_peer8(tbl.b0, my_rank));

    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    const int64_t tok_base = int64_t(bid) * dim;
    float v[VEC_PASSES][8];
    uint4 raw_bf16[VEC_PASSES];
    #pragma unroll
    for (int p = 0; p < VEC_PASSES; ++p) {
        const int idx8 = p * BLOCK_THR + tid;
        if (idx8 < dim8) {
            if constexpr (BF16_HOP0) {
                raw_bf16[p] = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + tok_base)[idx8];
            } else {
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, tok_base, idx8, v[p]);
            }
        }
    }

    __syncthreads();
    const uint64_t seq = s_seq;
    const int64_t slot_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid * TP_SIZE) * ring_dim;

    // Push my partial directly to ALL (TP_SIZE - 1) peers in parallel!
    #pragma unroll
    for (int d = 0; d < TP_SIZE; ++d) {
        if (d != my_rank) {
            float* dst_b0 = static_cast<float*>(select_peer8(tbl.b0, d));
            const int64_t dst_off = slot_base + int64_t(my_rank) * ring_dim;
            #pragma unroll
            for (int p = 0; p < VEC_PASSES; ++p) {
                const int idx8 = p * BLOCK_THR + tid;
                if (idx8 < dim8) {
                    if constexpr (BF16_HOP0) {
                        glc_slc_store_u4(reinterpret_cast<uint4*>(dst_b0 + dst_off) + idx8, raw_bf16[p]);
                    } else {
                        store_f32_8_uc(dst_b0, dst_off, idx8, v[p]);
                    }
                }
            }
        }
    }
    if constexpr (BF16_HOP0) {
        #pragma unroll
        for (int p = 0; p < VEC_PASSES; ++p) {
            const int idx8 = p * BLOCK_THR + tid;
            if (idx8 < dim8) unpack_u4_bf16_to_f32(raw_bf16[p], v[p]);
        }
    }
    wave_drain_vmcnt();
    __syncthreads();

    // Parallel 1-RTT signal & wait (threads 0..TP_SIZE-1 fire simultaneously!)
    if (tid < TP_SIZE && tid != my_rank) {
        uint64_t* dst_fl = select_peer8(tbl.flags, tid);
        xgmi_signal_uc64(&dst_fl[kU64Data0 + fullmesh_flag_slot<TP_SIZE, SINGLE_TOK>(bid, my_rank)], seq);
    }
    if (tid < TP_SIZE && tid != my_rank) {
        xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fullmesh_flag_slot<TP_SIZE, SINGLE_TOK>(bid, tid)], seq);
    }
    __syncthreads();

    // Deterministic binary-tree reduction in exact rank order (0+1)+(2+3) [+ ((4+5)+(6+7))]
    #pragma unroll
    for (int p = 0; p < VEC_PASSES; ++p) {
        const int idx8 = p * BLOCK_THR + tid;
        if (idx8 < dim8) {
            float acc[8];
            auto load_rank = [&](int rk, float out[8]) {
                if (rk == my_rank) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) out[i] = v[p][i];
                } else {
                    const int64_t roff = slot_base + int64_t(rk) * ring_dim;
                    if constexpr (BF16_HOP0) {
                        unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + roff) + idx8), out);
                    } else {
                        load_f32_8_glc(local_b0, roff, idx8, out);
                    }
                }
            };
            float r0[8], r1[8], r2[8], r3[8];
            load_rank(0, r0); load_rank(1, r1); load_rank(2, r2); load_rank(3, r3);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = (r0[i] + r1[i]) + (r2[i] + r3[i]);
            if constexpr (TP_SIZE == 8) {
                float r4[8], r5[8], r6[8], r7[8];
                load_rank(4, r4); load_rank(5, r5); load_rank(6, r6); load_rank(7, r7);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = acc[i] + ((r4[i] + r5[i]) + (r6[i] + r7[i]));
            }
            if (!extra_before_ar && extra_bf16 != nullptr) {
                float ex[8];
                unpack_u4_bf16_to_f32(reinterpret_cast<const uint4*>(extra_bf16 + tok_base)[idx8], ex);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = bf16_to_f32(f32_to_bf16_rne(acc[i])) + ex[i];
            }
            out_bf16[int64_t(bid) * dim8 + idx8] = pack_f32_to_u4_bf16(acc);
        }
    }

    if constexpr (SINGLE_TOK) {
        if (tid == 0) {
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        __syncthreads();
        if (tid == 0) {
            uint32_t done = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64LocalDone), 1u,
                                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (done == static_cast<uint32_t>(gridDim.x)) {
                __hip_atomic_store(u32_ptr(local_flags, kU64LocalDone), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// TP=4 Asymmetric Direct-Link Tree AllReduce (1-CTA/tok, T<=64, lossless BF16_HOP0 for ALL T>=1!)
template <bool SINGLE_TOK, int BLOCK_THR, bool IS_HUB, bool BF16_HOP0>
__global__ __launch_bounds__(BLOCK_THR)
void xgmi_ar_decode_tree4_vec_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p1_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags, uint64_t* __restrict__ p2_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask,
    int32_t dim, int64_t ring_dim,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    uint4* __restrict__ out_bf16
) {
    __shared__ uint64_t s_seq;
    const int bid   = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int fslot = SINGLE_TOK ? 0 : cta_flag_slot(bid);
    const int tid   = int(threadIdx.x);
    const int dim8  = dim >> 3;
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    const int64_t tok_base = int64_t(bid) * dim;
    float v[8];
    [[maybe_unused]] uint4 raw_bf16 = make_uint4(0u, 0u, 0u, 0u);
    if (tid < dim8) {
        if constexpr (BF16_HOP0 && !IS_HUB) {
            raw_bf16 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + tok_base)[tid];
        } else {
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, tok_base, tid, v);
        }
    }

    __syncthreads();
    const uint64_t seq = s_seq;
    const int64_t ring_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid) * ring_dim;

    if constexpr (!IS_HUB) {
        if (tid < dim8) {
            if constexpr (BF16_HOP0) {
                glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + ring_base) + tid, raw_bf16);
            } else {
                store_f32_8_uc(p1_b0, ring_base, tid, v);
            }
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) { xgmi_signal_uc64(&p1_flags[kU64Data0 + fslot], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data2 + fslot], seq); }
        __syncthreads();
        if (tid < dim8) load_f32_8_glc(local_b2, ring_base, tid, v);
    } else {
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fslot], seq);
        __syncthreads();
        if (tid < dim8) {
            float pv[8];
            if constexpr (BF16_HOP0) {
                unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + ring_base) + tid), pv);
            } else {
                load_f32_8_glc(local_b0, ring_base, tid, pv);
            }
            const bool lt1 = (lt_mask & 1u) != 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], pv[i], lt1);
            store_f32_8_uc(p2_b1, ring_base, tid, v);
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) { xgmi_signal_uc64(&p2_flags[kU64Data1 + fslot], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data1 + fslot], seq); }
        __syncthreads();
        if (tid < dim8) {
            float pv[8];
            load_f32_8_glc(local_b1, ring_base, tid, pv);
            const bool lt2 = (lt_mask & 2u) != 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], pv[i], lt2);
            store_f32_8_uc(p1_b2, ring_base, tid, v);
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data2 + fslot], seq);
    }

    if (tid < dim8) {
        if (!extra_before_ar && extra_bf16 != nullptr) {
            float ex[8];
            unpack_u4_bf16_to_f32(reinterpret_cast<const uint4*>(extra_bf16 + tok_base)[tid], ex);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = bf16_to_f32(f32_to_bf16_rne(v[i])) + ex[i];
        }
        out_bf16[int64_t(bid) * dim8 + tid] = pack_f32_to_u4_bf16(v);
    }

    if constexpr (SINGLE_TOK) {
        if (tid == 0) {
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        __syncthreads();
        if (tid == 0) {
            uint32_t done = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64LocalDone), 1u,
                                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (done == static_cast<uint32_t>(gridDim.x)) {
                __hip_atomic_store(u32_ptr(local_flags, kU64LocalDone), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// ============================================================================
// 2b. Bandwidth-Optimal Persistent Multi-Chunk Reduce-Scatter + All-Gather (RS+AG)
//     Dispatched for payload >= 64 KiB (eliminates T=64 vs 65 cliff!).
//     - Single persistent kernel launch across ALL chunks (0 per-chunk host launches!)
//     - Double-buffered ping-pong [slot 0 / 1] -> 100% WAR-free, 0 per-chunk exit barriers!
//     - 16B float4/uint4 coalesced nontemporal bursts (4x unrolled -> saturates 200 GB/s!)
//     - Lossless BF16_HOP0 on RS0 + BF16 on ALL AG hops -> 2x-3.56x less wire traffic!
//     - 100% bit-exact (0-ULP) with Butterfly/Tree4 & 100% in-place safe (out == partial_in)!
// ============================================================================
__device__ __forceinline__ void xgmi_pf_signal_then_wait_diff2(
    uint64_t* local_flags, uint64_t* sig_peer_flags,
    int u64_sig_off, uint64_t sig_seq,
    int u64_wait_off, uint64_t wait_seq,
    uint64_t wake_target, uint32_t num_ctas
) {
    wave_drain_vmcnt();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t arr = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64PfArr), 1u,
                                              __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (arr == num_ctas) {
            __hip_atomic_store(u32_ptr(local_flags, kU64PfArr), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            xgmi_signal_uc64(&sig_peer_flags[u64_sig_off], sig_seq);
            xgmi_wait_ge_uc64(&local_flags[u64_wait_off], wait_seq);
            __hip_atomic_store(&local_flags[kU64PfWake], wake_target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(&local_flags[kU64PfWake], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < wake_target) {
                asm volatile("s_sleep 1" ::: "memory");
            }
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
}

// remove duplicate add_extra_after_u4 (defined above section 2a)

// Persistent Multi-Chunk 2-Shot RS+AG for TP=2 (with overlapped Phase-C unpack!)
template <bool BF16_HOP0>
__global__ __launch_bounds__(256)
void xgmi_ar_rsag_tp2_kernel(
    uint8_t* __restrict__ local_b0, uint8_t* __restrict__ local_b1,
    uint8_t* __restrict__ p1_b0,    uint8_t* __restrict__ p1_b1,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ seq_counter_dev,
    uint32_t lt_mask, int32_t c0,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    uint4* __restrict__ out_bf16_u4,
    int64_t total_vec_elems, int64_t max_chunk_elems, size_t half_bytes
) {
    __shared__ uint64_t s_seq0;
    const int tid   = int(threadIdx.x);
    const int bid   = int(blockIdx.x);
    const int nctas = int(gridDim.x);
    if (tid == 0) s_seq0 = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq0 = s_seq0;
    const bool hs       = (lt_mask & kLtHostStaged) != 0u;

    xgmi_pf_entry_barrier<2>(local_flags, p1_flags, local_flags, local_flags, seq0, static_cast<uint32_t>(nctas), hs);

    const bool lt1         = (lt_mask & 1u) != 0u;
    const bool extra_after = (!extra_before_ar && extra_bf16 != nullptr);
    const uint4* ex_u4_all = reinterpret_cast<const uint4*>(extra_bf16);

    int64_t prev_peer_off8 = 0;
    int64_t prev_half8     = 0;
    int     prev_slot      = 0;
    bool    has_prev       = false;
    uint64_t chunk_idx     = 0;

    for (int64_t off = 0; off < total_vec_elems; off += max_chunk_elems, ++chunk_idx) {
        const int64_t chunk = (total_vec_elems - off < max_chunk_elems) ? (total_vec_elems - off) : max_chunk_elems;
        const int64_t half  = chunk >> 1; // multiple of 8 elems!
        const int64_t half8 = half >> 3;
        const int     slot  = int(chunk_idx & 1ULL);
        const uint64_t s_rs = seq0 + chunk_idx * 2ULL;
        const uint64_t s_ag = s_rs + 1ULL;

        const int64_t my_off    = off + (c0 ? half : 0LL);
        const int64_t peer_off  = off + (c0 ? 0LL : half);
        const int64_t my_off8   = my_off >> 3;
        const int64_t peer_off8 = peer_off >> 3;

        uint8_t* lb0_s = local_b0 + size_t(slot) * half_bytes;
        uint8_t* pb0_s = p1_b0    + size_t(slot) * half_bytes;
        uint4*   pb1_s = reinterpret_cast<uint4*>(p1_b1 + size_t(slot) * half_bytes);

        const int64_t lo8 = (int64_t(bid) * half8) / nctas;
        const int64_t hi8 = (int64_t(bid + 1) * half8) / nctas;

        // Phase A (RS0): push peer_off half -> p1_b0[slot] (4x unrolled coalesced bursts!)
        // Simultaneously overlap previous chunk's local HBM unpack if has_prev!
        if (has_prev) {
            const uint4* prev_lb1 = reinterpret_cast<const uint4*>(local_b1 + size_t(prev_slot) * half_bytes);
            const int64_t plo8 = (int64_t(bid) * prev_half8) / nctas;
            const int64_t phi8 = (int64_t(bid + 1) * prev_half8) / nctas;
            for (int64_t i = plo8 + tid; i < phi8; i += 256) {
                uint4 u = glc_load_u4(&prev_lb1[i]);
                if (extra_after) u = add_extra_after_u4(u, ex_u4_all[prev_peer_off8 + i]);
                out_bf16_u4[prev_peer_off8 + i] = u;
            }
        }

        if constexpr (BF16_HOP0) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + peer_off);
            uint4*       dst_u4 = reinterpret_cast<uint4*>(pb0_s);
            int64_t i = lo8 + tid;
            for (; i + 3 * 256 < hi8; i += 4 * 256) {
                const uint4 a0 = src_u4[i + 0 * 256];
                const uint4 a1 = src_u4[i + 1 * 256];
                const uint4 a2 = src_u4[i + 2 * 256];
                const uint4 a3 = src_u4[i + 3 * 256];
                glc_slc_store_u4(&dst_u4[i + 0 * 256], a0);
                glc_slc_store_u4(&dst_u4[i + 1 * 256], a1);
                glc_slc_store_u4(&dst_u4[i + 2 * 256], a2);
                glc_slc_store_u4(&dst_u4[i + 3 * 256], a3);
            }
            for (; i < hi8; i += 256) {
                glc_slc_store_u4(&dst_u4[i], src_u4[i]);
            }
        } else {
            float* dst_f = reinterpret_cast<float*>(pb0_s);
            for (int64_t i = lo8 + tid; i < hi8; i += 256) {
                float v[8];
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, peer_off, int(i), v);
                store_f32_8_uc(dst_f, 0, int(i), v);
            }
        }
        xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, s_rs, 1ULL, static_cast<uint32_t>(nctas), hs);

        // Phase B (Reduce + AG0): FP32 reduce owned half -> pack BF16 -> write out_bf16 AND p1_b1[slot]!
        if constexpr (BF16_HOP0) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + my_off);
            const uint4* peer_u4 = reinterpret_cast<const uint4*>(lb0_s);
            for (int64_t i = lo8 + tid; i < hi8; i += 256) {
                float mv[8], pv[8];
                unpack_u4_bf16_to_f32(src_u4[i], mv);
                unpack_u4_bf16_to_f32(glc_load_u4(&peer_u4[i]), pv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) mv[k] = det_add(mv[k], pv[k], lt1);
                const uint4 ar_u4 = pack_f32_to_u4_bf16(mv);
                glc_slc_store_u4(&pb1_s[i], ar_u4);
                out_bf16_u4[my_off8 + i] = extra_after ? add_extra_after_u4(ar_u4, ex_u4_all[my_off8 + i]) : ar_u4;
            }
        } else {
            const float* peer_f = reinterpret_cast<const float*>(lb0_s);
            for (int64_t i = lo8 + tid; i < hi8; i += 256) {
                float mv[8], pv[8];
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, my_off, int(i), mv);
                load_f32_8_glc(peer_f, 0, int(i), pv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) mv[k] = det_add(mv[k], pv[k], lt1);
                const uint4 ar_u4 = pack_f32_to_u4_bf16(mv);
                glc_slc_store_u4(&pb1_s[i], ar_u4);
                out_bf16_u4[my_off8 + i] = extra_after ? add_extra_after_u4(ar_u4, ex_u4_all[my_off8 + i]) : ar_u4;
            }
        }
        xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData1, s_ag, 2ULL, static_cast<uint32_t>(nctas), hs);

        prev_peer_off8 = peer_off8;
        prev_half8     = half8;
        prev_slot      = slot;
        has_prev       = true;
    }

    // Unpack final chunk's peer half -> out_bf16
    if (has_prev) {
        const uint4* prev_lb1 = reinterpret_cast<const uint4*>(local_b1 + size_t(prev_slot) * half_bytes);
        const int64_t plo8 = (int64_t(bid) * prev_half8) / nctas;
        const int64_t phi8 = (int64_t(bid + 1) * prev_half8) / nctas;
        for (int64_t i = plo8 + tid; i < phi8; i += 256) {
            uint4 u = glc_load_u4(&prev_lb1[i]);
            if (extra_after) u = add_extra_after_u4(u, ex_u4_all[prev_peer_off8 + i]);
            out_bf16_u4[prev_peer_off8 + i] = u;
        }
    }

    const uint64_t seq_final = (chunk_idx > 0) ? (seq0 + chunk_idx * 2ULL - 1ULL) : seq0;
    xgmi_pf_exit_barrier<2>(local_flags, p1_flags, local_flags, local_flags, seq_counter_dev, seq_final, static_cast<uint32_t>(nctas), hs);
}

// Persistent Multi-Chunk Hypercube RS+AG for TP=4 (2.67x less inter-OAM traffic, 0 local_b0 double-writes!)
template <bool BF16_HOP0>
__global__ __launch_bounds__(256)
void xgmi_ar_rsag_tp4_kernel(
    uint8_t* __restrict__ local_b0, uint8_t* __restrict__ local_b1, uint8_t* __restrict__ local_b2,
    uint8_t* __restrict__ p1_b0,    uint8_t* __restrict__ p2_b1,
    uint8_t* __restrict__ p2_b2,    uint8_t* __restrict__ p1_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags, uint64_t* __restrict__ p2_flags,
    uint64_t* __restrict__ seq_counter_dev,
    uint32_t lt_mask, int32_t cube_coord,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    uint4* __restrict__ out_bf16_u4,
    int64_t total_vec_elems, int64_t max_chunk_elems, size_t half_bytes
) {
    __shared__ uint64_t s_seq0;
    const int tid   = int(threadIdx.x);
    const int bid   = int(blockIdx.x);
    const int nctas = int(gridDim.x);
    if (tid == 0) s_seq0 = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq0 = s_seq0;
    const bool hs       = (lt_mask & kLtHostStaged) != 0u;

    xgmi_pf_entry_barrier<4>(local_flags, p1_flags, p2_flags, local_flags, seq0, static_cast<uint32_t>(nctas), hs);

    const bool lt1         = (lt_mask & 1u) != 0u;
    const bool lt2         = (lt_mask & 2u) != 0u;
    const int  c0          = cube_coord & 1;
    const int  c1          = (cube_coord >> 1) & 1;
    const bool extra_after = (!extra_before_ar && extra_bf16 != nullptr);
    const uint4* ex_u4_all = reinterpret_cast<const uint4*>(extra_bf16);

    uint64_t chunk_idx = 0;
    for (int64_t off = 0; off < total_vec_elems; off += max_chunk_elems, ++chunk_idx) {
        const int64_t chunk = (total_vec_elems - off < max_chunk_elems) ? (total_vec_elems - off) : max_chunk_elems;
        const int64_t Q     = chunk >> 2; // multiple of 8 elems!
        const int64_t Q8    = Q >> 3;
        const int64_t H8    = Q8 << 1;
        const int     slot  = int(chunk_idx & 1ULL);
        const uint64_t s_rs = seq0 + chunk_idx * 2ULL;
        const uint64_t s_ag = s_rs + 1ULL;

        const size_t ag0_byte_off = ((size_t(Q) * 2ULL) + 255ULL) & ~255ULL;
        uint8_t* lb0_s     = local_b0 + size_t(slot) * half_bytes;
        float*   lb1_s     = reinterpret_cast<float*>(local_b1 + size_t(slot) * half_bytes);
        uint4*   lb2_ag1   = reinterpret_cast<uint4*>(local_b2 + size_t(slot) * half_bytes);
        uint4*   lb2_ag0   = reinterpret_cast<uint4*>(local_b2 + size_t(slot) * half_bytes + ag0_byte_off);
        uint8_t* pb0_s     = p1_b0    + size_t(slot) * half_bytes;
        float*   pb1_s     = reinterpret_cast<float*>(p2_b1 + size_t(slot) * half_bytes);
        uint4*   pb2_ag1   = reinterpret_cast<uint4*>(p2_b2 + size_t(slot) * half_bytes);
        uint4*   pb2_ag0   = reinterpret_cast<uint4*>(p1_b2 + size_t(slot) * half_bytes + ag0_byte_off);

        const int64_t h_lo8 = (int64_t(bid) * H8) / nctas;
        const int64_t h_hi8 = (int64_t(bid + 1) * H8) / nctas;
        const int64_t q_lo8 = (int64_t(bid) * Q8) / nctas;
        const int64_t q_hi8 = (int64_t(bid + 1) * Q8) / nctas;

        // RS0 (P1): send Half(1 - c0) [2Q elems] -> p1_b0[slot]
        const int64_t other_h_off = off + int64_t(1 - c0) * (2 * Q);
        if constexpr (BF16_HOP0) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + other_h_off);
            uint4*       dst_u4 = reinterpret_cast<uint4*>(pb0_s);
            for (int64_t i = h_lo8 + tid; i < h_hi8; i += 256) glc_slc_store_u4(&dst_u4[i], src_u4[i]);
        } else {
            float* dst_f = reinterpret_cast<float*>(pb0_s);
            for (int64_t i = h_lo8 + tid; i < h_hi8; i += 256) {
                float v[8];
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, other_h_off, int(i), v);
                store_f32_8_uc(dst_f, 0, int(i), v);
            }
        }
        xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, s_rs, 1ULL, static_cast<uint32_t>(nctas), hs);

        // RS1 (P2): reduce Quad(c0, 1 - c1) [Q elems] -> send FP32 to p2_b1[slot]
        const int64_t p2_q_off = off + int64_t(c0 * 2 + (1 - c1)) * Q;
        const int64_t b0_p2_q8 = int64_t(1 - c1) * Q8;
        for (int64_t i = q_lo8 + tid; i < q_hi8; i += 256) {
            float mv[8], pv[8];
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, p2_q_off, int(i), mv);
            if constexpr (BF16_HOP0) {
                unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(lb0_s) + b0_p2_q8 + i), pv);
            } else {
                load_f32_8_glc(reinterpret_cast<const float*>(lb0_s), int64_t(1 - c1) * Q, int(i), pv);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) mv[k] = det_add(mv[k], pv[k], lt1);
            store_f32_8_uc(pb1_s, 0, int(i), mv);
        }
        xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, s_rs, 2ULL, static_cast<uint32_t>(nctas), hs);

        // Reduce + AG1 (P2): complete owned Quad(c0, c1) -> write out_bf16 AND p2_b2_ag1!
        const int64_t my_q_off  = off + int64_t(c0 * 2 + c1) * Q;
        const int64_t my_q_off8 = my_q_off >> 3;
        const int64_t b0_my_q8  = int64_t(c1) * Q8;
        for (int64_t i = q_lo8 + tid; i < q_hi8; i += 256) {
            float mv[8], p0[8], p1[8];
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, my_q_off, int(i), mv);
            if constexpr (BF16_HOP0) {
                unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(lb0_s) + b0_my_q8 + i), p0);
            } else {
                load_f32_8_glc(reinterpret_cast<const float*>(lb0_s), int64_t(c1) * Q, int(i), p0);
            }
            load_f32_8_glc(lb1_s, 0, int(i), p1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) mv[k] = det_add(det_add(mv[k], p0[k], lt1), p1[k], lt2);
            const uint4 ar_u4 = pack_f32_to_u4_bf16(mv);
            out_bf16_u4[my_q_off8 + i] = ar_u4;
            glc_slc_store_u4(&pb2_ag1[i], ar_u4);
        }
        xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, s_ag, 1ULL, static_cast<uint32_t>(nctas), hs);
        sybila::kernels::core::cdna_inv_l1();

        // AG0 (P1): write P2's reduced Quad(c0, 1 - c1) to out_bf16 AND push contiguous Half(c0) -> p1_b2_ag0!
        // Pure AR values are pushed to P1 BEFORE fusing optional extra_after into local out_bf16 (0 extra barriers!).
        const int64_t p2_q_off8 = p2_q_off >> 3;
        const int64_t c1_q8     = int64_t(c1) * Q8;
        const int64_t oc1_q8    = int64_t(1 - c1) * Q8;
        for (int64_t i = q_lo8 + tid; i < q_hi8; i += 256) {
            const uint4 u_peer = glc_load_u4(&lb2_ag1[i]);
            const uint4 u_mine = out_bf16_u4[my_q_off8 + i];
            glc_slc_store_u4(&pb2_ag0[c1_q8  + i], u_mine);
            glc_slc_store_u4(&pb2_ag0[oc1_q8 + i], u_peer);
            out_bf16_u4[p2_q_off8 + i] = extra_after ? add_extra_after_u4(u_peer, ex_u4_all[p2_q_off8 + i]) : u_peer;
            if (extra_after) out_bf16_u4[my_q_off8 + i] = add_extra_after_u4(u_mine, ex_u4_all[my_q_off8 + i]);
        }
        xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, s_ag, 2ULL, static_cast<uint32_t>(nctas), hs);

        // Unpack P1's Half(1 - c0) -> out_bf16
        const int64_t other_h_off8 = other_h_off >> 3;
        for (int64_t i = h_lo8 + tid; i < h_hi8; i += 256) {
            uint4 u = glc_load_u4(&lb2_ag0[i]);
            if (extra_after) u = add_extra_after_u4(u, ex_u4_all[other_h_off8 + i]);
            out_bf16_u4[other_h_off8 + i] = u;
        }
    }

    const uint64_t seq_final = (chunk_idx > 0) ? (seq0 + chunk_idx * 2ULL - 1ULL) : seq0;
    xgmi_pf_exit_barrier<4>(local_flags, p1_flags, p2_flags, local_flags, seq_counter_dev, seq_final, static_cast<uint32_t>(nctas), hs);
}

// Persistent Multi-Chunk Hypercube / Twisted-Cube RS+AG for TP=8 (3.56x less inter-OAM traffic!)
template <bool BF16_HOP0>
__global__ __launch_bounds__(256)
void xgmi_ar_rsag_tp8_kernel(
    uint8_t* __restrict__ local_b0, uint8_t* __restrict__ local_b1, uint8_t* __restrict__ local_b2,
    uint8_t* __restrict__ p1_b0,    uint8_t* __restrict__ p2_b1,    uint8_t* __restrict__ p3_b2,
    uint8_t* __restrict__ p1_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev,
    uint32_t lt_mask, int32_t cube_coord,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    uint4* __restrict__ out_bf16_u4,
    int64_t total_vec_elems, int64_t max_chunk_elems, size_t half_bytes
) {
    __shared__ uint64_t s_seq0;
    const int tid   = int(threadIdx.x);
    const int bid   = int(blockIdx.x);
    const int nctas = int(gridDim.x);
    if (tid == 0) s_seq0 = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq0 = s_seq0;
    const bool hs       = (lt_mask & kLtHostStaged) != 0u;

    xgmi_pf_entry_barrier<8>(local_flags, p1_flags, p2_flags, p3_flags, seq0, static_cast<uint32_t>(nctas), hs);

    const bool lt1         = (lt_mask & 1u) != 0u;
    const bool lt2         = (lt_mask & 2u) != 0u;
    const bool lt3         = (lt_mask & 4u) != 0u;
    const int  c0          = cube_coord & 1;
    const int  c1          = (cube_coord >> 1) & 1;
    const int  c2          = (cube_coord >> 2) & 1;
    const bool extra_after = (!extra_before_ar && extra_bf16 != nullptr);
    const uint4* ex_u4_all = reinterpret_cast<const uint4*>(extra_bf16);

    uint64_t chunk_idx = 0;
    for (int64_t off = 0; off < total_vec_elems; off += max_chunk_elems, ++chunk_idx) {
        const int64_t chunk = (total_vec_elems - off < max_chunk_elems) ? (total_vec_elems - off) : max_chunk_elems;
        const int64_t E     = chunk >> 3; // multiple of 8 elems!
        const int64_t E8    = E >> 3;
        const int64_t Q8    = E8 << 1;
        const int64_t H8    = E8 << 2;
        const int     slot  = int(chunk_idx & 1ULL);
        const uint64_t s_rs = seq0 + chunk_idx * 2ULL;
        const uint64_t s_ag = s_rs + 1ULL;

        const size_t ag1_b1_off = ((size_t(chunk)) + 255ULL) & ~255ULL;                 // after RS1 (C bytes)
        const size_t ag2_b2_off = ((size_t(E) * 4ULL) + 255ULL) & ~255ULL;              // after RS2 (0.5C bytes)
        const size_t ag0_b2_off = ag2_b2_off + (((size_t(E) * 2ULL) + 255ULL) & ~255ULL); // after AG2 (0.25C bytes)

        uint8_t* lb0_s   = local_b0 + size_t(slot) * half_bytes;
        float*   lb1_rs1 = reinterpret_cast<float*>(local_b1 + size_t(slot) * half_bytes);
        uint4*   lb1_ag1 = reinterpret_cast<uint4*>(local_b1 + size_t(slot) * half_bytes + ag1_b1_off);
        float*   lb2_rs2 = reinterpret_cast<float*>(local_b2 + size_t(slot) * half_bytes);
        uint4*   lb2_ag2 = reinterpret_cast<uint4*>(local_b2 + size_t(slot) * half_bytes + ag2_b2_off);
        uint4*   lb2_ag0 = reinterpret_cast<uint4*>(local_b2 + size_t(slot) * half_bytes + ag0_b2_off);

        uint8_t* pb0_s   = p1_b0 + size_t(slot) * half_bytes;
        float*   pb1_rs1 = reinterpret_cast<float*>(p2_b1 + size_t(slot) * half_bytes);
        uint4*   pb1_ag1 = reinterpret_cast<uint4*>(p2_b1 + size_t(slot) * half_bytes + ag1_b1_off);
        float*   pb2_rs2 = reinterpret_cast<float*>(p3_b2 + size_t(slot) * half_bytes);
        uint4*   pb2_ag2 = reinterpret_cast<uint4*>(p3_b2 + size_t(slot) * half_bytes + ag2_b2_off);
        uint4*   pb2_ag0 = reinterpret_cast<uint4*>(p1_b2 + size_t(slot) * half_bytes + ag0_b2_off);

        const int64_t h_lo8 = (int64_t(bid) * H8) / nctas;
        const int64_t h_hi8 = (int64_t(bid + 1) * H8) / nctas;
        const int64_t q_lo8 = (int64_t(bid) * Q8) / nctas;
        const int64_t q_hi8 = (int64_t(bid + 1) * Q8) / nctas;
        const int64_t e_lo8 = (int64_t(bid) * E8) / nctas;
        const int64_t e_hi8 = (int64_t(bid + 1) * E8) / nctas;

        // RS0 (P1): send Half(1 - c0) [4E elems] -> p1_b0[slot]
        const int64_t other_h_off = off + int64_t(1 - c0) * (4 * E);
        if constexpr (BF16_HOP0) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + other_h_off);
            uint4*       dst_u4 = reinterpret_cast<uint4*>(pb0_s);
            for (int64_t i = h_lo8 + tid; i < h_hi8; i += 256) glc_slc_store_u4(&dst_u4[i], src_u4[i]);
        } else {
            float* dst_f = reinterpret_cast<float*>(pb0_s);
            for (int64_t i = h_lo8 + tid; i < h_hi8; i += 256) {
                float v[8];
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, other_h_off, int(i), v);
                store_f32_8_uc(dst_f, 0, int(i), v);
            }
        }
        xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, s_rs, 1ULL, static_cast<uint32_t>(nctas), hs);

        // RS1 (P2): reduce Quad(c0, 1 - c1) [2E elems] -> send FP32 to p2_b1[slot]
        const int64_t p2_q_off = off + int64_t(c0 * 4 + (1 - c1) * 2) * E;
        const int64_t b0_p2_q8 = int64_t(1 - c1) * Q8;
        for (int64_t i = q_lo8 + tid; i < q_hi8; i += 256) {
            float mv[8], p0[8];
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, p2_q_off, int(i), mv);
            if constexpr (BF16_HOP0) {
                unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(lb0_s) + b0_p2_q8 + i), p0);
            } else {
                load_f32_8_glc(reinterpret_cast<const float*>(lb0_s), int64_t(1 - c1) * (2 * E), int(i), p0);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) mv[k] = det_add(mv[k], p0[k], lt1);
            store_f32_8_uc(pb1_rs1, 0, int(i), mv);
        }
        xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, s_rs, 2ULL, static_cast<uint32_t>(nctas), hs);

        // RS2 (P3): reduce Eighth(c0, c1, 1 - c2) [E elems] -> send FP32 to p3_b2[slot]
        const int64_t p3_e_off = off + int64_t(c0 * 4 + c1 * 2 + (1 - c2)) * E;
        const int64_t b0_p3_e8 = int64_t(c1 * 2 + (1 - c2)) * E8;
        for (int64_t i = e_lo8 + tid; i < e_hi8; i += 256) {
            float mv[8], p0[8], p1[8];
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, p3_e_off, int(i), mv);
            if constexpr (BF16_HOP0) {
                unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(lb0_s) + b0_p3_e8 + i), p0);
            } else {
                load_f32_8_glc(reinterpret_cast<const float*>(lb0_s), int64_t(c1 * 2 + (1 - c2)) * E, int(i), p0);
            }
            load_f32_8_glc(lb1_rs1, int64_t(1 - c2) * E, int(i), p1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) mv[k] = det_add(det_add(mv[k], p0[k], lt1), p1[k], lt2);
            store_f32_8_uc(pb2_rs2, 0, int(i), mv);
        }
        xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, s_rs, 3ULL, static_cast<uint32_t>(nctas), hs);

        // Reduce + AG2 (P3): complete owned Eighth(c0, c1, c2) -> write out_bf16 AND p3_b2_ag2!
        const int64_t my_e_off  = off + int64_t(c0 * 4 + c1 * 2 + c2) * E;
        const int64_t my_e_off8 = my_e_off >> 3;
        const int64_t b0_my_e8  = int64_t(c1 * 2 + c2) * E8;
        for (int64_t i = e_lo8 + tid; i < e_hi8; i += 256) {
            float mv[8], p0[8], p1[8], p2[8];
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, my_e_off, int(i), mv);
            if constexpr (BF16_HOP0) {
                unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(lb0_s) + b0_my_e8 + i), p0);
            } else {
                load_f32_8_glc(reinterpret_cast<const float*>(lb0_s), int64_t(c1 * 2 + c2) * E, int(i), p0);
            }
            load_f32_8_glc(lb1_rs1, int64_t(c2) * E, int(i), p1);
            load_f32_8_glc(lb2_rs2, 0, int(i), p2);
            #pragma unroll
            for (int k = 0; k < 8; ++k) mv[k] = det_add(det_add(det_add(mv[k], p0[k], lt1), p1[k], lt2), p2[k], lt3);
            const uint4 ar_u4 = pack_f32_to_u4_bf16(mv);
            out_bf16_u4[my_e_off8 + i] = ar_u4;
            glc_slc_store_u4(&pb2_ag2[i], ar_u4);
        }
        xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, s_ag, 1ULL, static_cast<uint32_t>(nctas), hs);
        sybila::kernels::core::cdna_inv_l1();

        // AG1 (P2): unpack P3's Eighth -> out_bf16, push contiguous Quad(c0, c1) -> p2_b1_ag1!
        const int64_t p3_e_off8 = p3_e_off >> 3;
        const int64_t c2_e8     = int64_t(c2) * E8;
        const int64_t oc2_e8    = int64_t(1 - c2) * E8;
        for (int64_t i = e_lo8 + tid; i < e_hi8; i += 256) {
            const uint4 u_peer = glc_load_u4(&lb2_ag2[i]);
            const uint4 u_mine = out_bf16_u4[my_e_off8 + i];
            out_bf16_u4[p3_e_off8 + i] = u_peer;
            glc_slc_store_u4(&pb1_ag1[c2_e8  + i], u_mine);
            glc_slc_store_u4(&pb1_ag1[oc2_e8 + i], u_peer);
        }
        xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, s_ag, 2ULL, static_cast<uint32_t>(nctas), hs);
        sybila::kernels::core::cdna_inv_l1();

        // AG0 (P1): unpack P2's Quad -> out_bf16, push contiguous Half(c0) -> p1_b2_ag0!
        // Pure AR values are pushed to P1 BEFORE fusing optional extra_after into local out_bf16 (0 extra barriers!).
        const int64_t my_q_off8 = (off + int64_t(c0 * 4 + c1 * 2) * E) >> 3;
        const int64_t p2_q_off8 = p2_q_off >> 3;
        const int64_t c1_q8     = int64_t(c1) * Q8;
        const int64_t oc1_q8    = int64_t(1 - c1) * Q8;
        for (int64_t i = q_lo8 + tid; i < q_hi8; i += 256) {
            const uint4 u_peer = glc_load_u4(&lb1_ag1[i]);
            const uint4 u_mine = out_bf16_u4[my_q_off8 + i];
            glc_slc_store_u4(&pb2_ag0[c1_q8  + i], u_mine);
            glc_slc_store_u4(&pb2_ag0[oc1_q8 + i], u_peer);
            out_bf16_u4[p2_q_off8 + i] = extra_after ? add_extra_after_u4(u_peer, ex_u4_all[p2_q_off8 + i]) : u_peer;
            if (extra_after) out_bf16_u4[my_q_off8 + i] = add_extra_after_u4(u_mine, ex_u4_all[my_q_off8 + i]);
        }
        xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, s_ag, 3ULL, static_cast<uint32_t>(nctas), hs);

        // Unpack P1's Half(1 - c0) -> out_bf16
        const int64_t other_h_off8 = other_h_off >> 3;
        for (int64_t i = h_lo8 + tid; i < h_hi8; i += 256) {
            uint4 u = glc_load_u4(&lb2_ag0[i]);
            if (extra_after) u = add_extra_after_u4(u, ex_u4_all[other_h_off8 + i]);
            out_bf16_u4[other_h_off8 + i] = u;
        }
    }

    const uint64_t seq_final = (chunk_idx > 0) ? (seq0 + chunk_idx * 2ULL - 1ULL) : seq0;
    xgmi_pf_exit_barrier<8>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq_final, static_cast<uint32_t>(nctas), hs);
}

// Persistent Multi-Chunk Tree4 RS+AG for Asymmetric TP=4 (100% 1-hop weight-15 links! Zero 3-hop traffic!)
template <bool IS_HUB, bool BF16_HOP0>
__global__ __launch_bounds__(256)
void xgmi_ar_rsag_tree4_kernel(
    uint8_t* __restrict__ local_b0, uint8_t* __restrict__ local_b1, uint8_t* __restrict__ local_b2,
    uint8_t* __restrict__ p1_b0,    uint8_t* __restrict__ p2_b1,
    uint8_t* __restrict__ p2_b2,    uint8_t* __restrict__ p1_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags, uint64_t* __restrict__ p2_flags,
    uint64_t* __restrict__ seq_counter_dev,
    uint32_t lt_mask,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    uint4* __restrict__ out_bf16_u4,
    int64_t total_vec_elems, int64_t max_chunk_elems, size_t half_bytes
) {
    __shared__ uint64_t s_seq0;
    const int tid   = int(threadIdx.x);
    const int bid   = int(blockIdx.x);
    const int nctas = int(gridDim.x);
    if (tid == 0) s_seq0 = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq0 = s_seq0;

    xgmi_pf_tree4_entry_barrier<IS_HUB>(local_flags, p1_flags, p2_flags, seq0, static_cast<uint32_t>(nctas));

    const bool lt1         = (lt_mask & 1u) != 0u;
    const bool lt2         = (lt_mask & 2u) != 0u;
    const bool extra_after = (!extra_before_ar && extra_bf16 != nullptr);
    const uint4* ex_u4_all = reinterpret_cast<const uint4*>(extra_bf16);

    uint64_t chunk_idx = 0;
    for (int64_t off = 0; off < total_vec_elems; off += max_chunk_elems, ++chunk_idx) {
        const int64_t chunk = (total_vec_elems - off < max_chunk_elems) ? (total_vec_elems - off) : max_chunk_elems;
        const int64_t half  = chunk >> 1; // multiple of 8 elems!
        const int64_t half8 = half >> 3;
        const int64_t full8 = chunk >> 3;
        const int     slot  = int(chunk_idx & 1ULL);
        const uint64_t s_rs = seq0 + chunk_idx * 2ULL;
        const uint64_t s_ag = s_rs + 1ULL;

        uint8_t* lb0_s = local_b0 + size_t(slot) * half_bytes;
        float*   lb1_s = reinterpret_cast<float*>(local_b1 + size_t(slot) * half_bytes);
        uint4*   lb2_s = reinterpret_cast<uint4*>(local_b2 + size_t(slot) * half_bytes);
        uint8_t* pb0_s = p1_b0    + size_t(slot) * half_bytes;
        float*   pb1_s = reinterpret_cast<float*>(p2_b1    + size_t(slot) * half_bytes);
        uint4*   pb2_h = reinterpret_cast<uint4*>(p2_b2    + size_t(slot) * half_bytes);
        uint4*   pb2_l = reinterpret_cast<uint4*>(p1_b2    + size_t(slot) * half_bytes);

        if constexpr (!IS_HUB) {
            const int64_t lo8 = (int64_t(bid) * full8) / nctas;
            const int64_t hi8 = (int64_t(bid + 1) * full8) / nctas;
            if constexpr (BF16_HOP0) {
                const uint4* src_u4 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + off);
                uint4*       dst_u4 = reinterpret_cast<uint4*>(pb0_s);
                for (int64_t i = lo8 + tid; i < hi8; i += 256) glc_slc_store_u4(&dst_u4[i], src_u4[i]);
            } else {
                float* dst_f = reinterpret_cast<float*>(pb0_s);
                for (int64_t i = lo8 + tid; i < hi8; i += 256) {
                    float v[8];
                    load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, off, int(i), v);
                    store_f32_8_uc(dst_f, 0, int(i), v);
                }
            }
            xgmi_pf_signal_then_wait_diff2(local_flags, p1_flags, kU64PfData0, s_rs, kU64PfData2, s_ag,
                                           s_ag * 8ULL + 3ULL, static_cast<uint32_t>(nctas));
            const int64_t off8 = off >> 3;
            for (int64_t i = lo8 + tid; i < hi8; i += 256) {
                uint4 u = glc_load_u4(&lb2_s[i]);
                if (extra_after) u = add_extra_after_u4(u, ex_u4_all[off8 + i]);
                out_bf16_u4[off8 + i] = u;
            }
        } else {
            const int64_t h_lo8     = (int64_t(bid) * half8) / nctas;
            const int64_t h_hi8     = (int64_t(bid + 1) * half8) / nctas;
            const int64_t my_off    = off + (lt2 ? 0LL : half);
            const int64_t peer_off  = off + (lt2 ? half : 0LL);
            const int64_t my_h8     = lt2 ? 0LL : half8;
            const int64_t peer_h8   = lt2 ? half8 : 0LL;
            const int64_t my_off8   = my_off >> 3;
            const int64_t peer_off8 = peer_off >> 3;

            xgmi_pf_wait_only(local_flags, kU64PfData0, s_rs, 1ULL, static_cast<uint32_t>(nctas));

            // Hub RS: reduce (self + leaf) on peer Hub's half -> send FP32 (C/2 floats) over 1-hop P2!
            for (int64_t i = h_lo8 + tid; i < h_hi8; i += 256) {
                float mv[8], pv[8];
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, peer_off, int(i), mv);
                if constexpr (BF16_HOP0) {
                    unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(lb0_s) + peer_h8 + i), pv);
                } else {
                    load_f32_8_glc(reinterpret_cast<const float*>(lb0_s), lt2 ? half : 0LL, int(i), pv);
                }
                #pragma unroll
                for (int k = 0; k < 8; ++k) mv[k] = det_add(mv[k], pv[k], lt1);
                store_f32_8_uc(pb1_s, 0, int(i), mv);
            }
            xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, s_rs, 2ULL, static_cast<uint32_t>(nctas));

            // Hub Reduce + AG: complete owned half -> write out_bf16, Peer Hub p2_b2, AND Leaf p1_b2!
            for (int64_t i = h_lo8 + tid; i < h_hi8; i += 256) {
                float mv[8], p0[8], p1[8];
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, my_off, int(i), mv);
                if constexpr (BF16_HOP0) {
                    unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(lb0_s) + my_h8 + i), p0);
                } else {
                    load_f32_8_glc(reinterpret_cast<const float*>(lb0_s), lt2 ? 0LL : half, int(i), p0);
                }
                load_f32_8_glc(lb1_s, 0, int(i), p1);
                #pragma unroll
                for (int k = 0; k < 8; ++k) mv[k] = det_add(det_add(mv[k], p0[k], lt1), p1[k], lt2);
                const uint4 ar_u4 = pack_f32_to_u4_bf16(mv);
                glc_slc_store_u4(&pb2_h[i], ar_u4);
                glc_slc_store_u4(&pb2_l[my_h8 + i], ar_u4);
                out_bf16_u4[my_off8 + i] = extra_after ? add_extra_after_u4(ar_u4, ex_u4_all[my_off8 + i]) : ar_u4;
            }
            xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, s_ag, 1ULL, static_cast<uint32_t>(nctas));

            // Hub forwards Peer Hub's BF16 half -> Leaf p1_b2 AND own out_bf16, then signals Leaf!
            for (int64_t i = h_lo8 + tid; i < h_hi8; i += 256) {
                const uint4 u = glc_load_u4(&lb2_s[i]);
                glc_slc_store_u4(&pb2_l[peer_h8 + i], u);
                out_bf16_u4[peer_off8 + i] = extra_after ? add_extra_after_u4(u, ex_u4_all[peer_off8 + i]) : u;
            }
            xgmi_pf_signal_only(local_flags, p1_flags, kU64PfData2, s_ag, 3ULL, static_cast<uint32_t>(nctas));
        }
    }

    const uint64_t seq_final = (chunk_idx > 0) ? (seq0 + chunk_idx * 2ULL - 1ULL) : seq0;
    xgmi_pf_tree4_exit_barrier<IS_HUB>(local_flags, p1_flags, p2_flags, seq_counter_dev, seq_final, static_cast<uint32_t>(nctas));
}

// Vectorized 16B float4/uint4 Prefill / Arbitrary-Dim AllReduce (with scalar tail for odd lengths!)
template <int TP_SIZE, bool BF16_HOP0>
__global__ __launch_bounds__(256)
void xgmi_ar_prefill_chunked_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    uint16_t* __restrict__ out_bf16,
    int64_t elem_offset, int64_t chunk_elems
) {
    __shared__ uint64_t s_seq;
    const int tid   = int(threadIdx.x);
    const int bid   = int(blockIdx.x);
    const int nctas = int(gridDim.x);
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq = s_seq;
    const bool hs      = (lt_mask & kLtHostStaged) != 0u;

    xgmi_pf_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq, static_cast<uint32_t>(nctas), hs);

    const float*    pf = static_cast<const float*>(partial_in) + elem_offset;
    const uint16_t* pb = static_cast<const uint16_t*>(partial_in) + elem_offset;
    const uint16_t* eb = (extra_bf16 != nullptr) ? (extra_bf16 + elem_offset) : nullptr;
    uint16_t*       ob = out_bf16 + elem_offset;

    const bool vec_ok = ((chunk_elems & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(ob) & 15u) == 0u) &&
                        ((in_is_f32 ? (reinterpret_cast<uintptr_t>(pf) & 15u) : (reinterpret_cast<uintptr_t>(pb) & 15u)) == 0u) &&
                        (eb == nullptr || (reinterpret_cast<uintptr_t>(eb) & 15u) == 0u);

    const bool lt1 = (lt_mask & 1u) != 0u;
    const bool lt2 = (lt_mask & 2u) != 0u;
    const bool lt3 = (lt_mask & 4u) != 0u;

    if (vec_ok) {
        const int64_t n8  = chunk_elems >> 3;
        const int64_t lo8 = (int64_t(bid) * n8) / nctas;
        const int64_t hi8 = (int64_t(bid + 1) * n8) / nctas;
        uint4* ob4 = reinterpret_cast<uint4*>(ob);

        for (int64_t i = lo8 + tid; i < hi8; i += 256) {
            if constexpr (BF16_HOP0) {
                glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0) + i, reinterpret_cast<const uint4*>(pb)[i]);
            } else {
                float v[8];
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, elem_offset, int(i), v);
                store_f32_8_uc(p1_b0, 0, int(i), v);
            }
        }
        xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, seq, 1ULL, static_cast<uint32_t>(nctas), hs);

        if constexpr (TP_SIZE == 2) {
            for (int64_t i = lo8 + tid; i < hi8; i += 256) {
                float v[8], pv[8];
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, elem_offset, int(i), v);
                if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0) + i), pv);
                else                     load_f32_8_glc(local_b0, 0, int(i), pv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = det_add(v[k], pv[k], lt1);
                uint4 u = pack_f32_to_u4_bf16(v);
                if (!extra_before_ar && eb != nullptr) u = add_extra_after_u4(u, reinterpret_cast<const uint4*>(eb)[i]);
                ob4[i] = u;
            }
        } else {
            for (int64_t i = lo8 + tid; i < hi8; i += 256) {
                float v[8], pv[8];
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, elem_offset, int(i), v);
                if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0) + i), pv);
                else                     load_f32_8_glc(local_b0, 0, int(i), pv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = det_add(v[k], pv[k], lt1);
                store_f32_8_uc(p2_b1, 0, int(i), v);
                store_f32_8_uc(local_b0, 0, int(i), v);
            }
            xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, seq, 2ULL, static_cast<uint32_t>(nctas), hs);

            if constexpr (TP_SIZE == 4) {
                for (int64_t i = lo8 + tid; i < hi8; i += 256) {
                    float a[8], b[8];
                    load_f32_8_glc(local_b0, 0, int(i), a);
                    load_f32_8_glc(local_b1, 0, int(i), b);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) a[k] = det_add(a[k], b[k], lt2);
                    uint4 u = pack_f32_to_u4_bf16(a);
                    if (!extra_before_ar && eb != nullptr) u = add_extra_after_u4(u, reinterpret_cast<const uint4*>(eb)[i]);
                    ob4[i] = u;
                }
            } else {
                for (int64_t i = lo8 + tid; i < hi8; i += 256) {
                    float a[8], b[8];
                    load_f32_8_glc(local_b0, 0, int(i), a);
                    load_f32_8_glc(local_b1, 0, int(i), b);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) a[k] = det_add(a[k], b[k], lt2);
                    store_f32_8_uc(p3_b2, 0, int(i), a);
                    store_f32_8_uc(local_b1, 0, int(i), a);
                }
                xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, seq, 3ULL, static_cast<uint32_t>(nctas), hs);

                for (int64_t i = lo8 + tid; i < hi8; i += 256) {
                    float a[8], b[8];
                    load_f32_8_glc(local_b1, 0, int(i), a);
                    load_f32_8_glc(local_b2, 0, int(i), b);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) a[k] = det_add(a[k], b[k], lt3);
                    uint4 u = pack_f32_to_u4_bf16(a);
                    if (!extra_before_ar && eb != nullptr) u = add_extra_after_u4(u, reinterpret_cast<const uint4*>(eb)[i]);
                    ob4[i] = u;
                }
            }
        }
    } else {
        const int64_t lo = (int64_t(bid) * chunk_elems) / nctas;
        const int64_t hi = (int64_t(bid + 1) * chunk_elems) / nctas;

        for (int64_t i = lo + tid; i < hi; i += 256) {
            float v = in_is_f32 ? pf[i] : bf16_to_f32(pb[i]);
            if (extra_before_ar && eb != nullptr) v += bf16_to_f32(eb[i]);
            __builtin_nontemporal_store(v, &p1_b0[i]);
        }
        xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, seq, 1ULL, static_cast<uint32_t>(nctas), hs);

        if constexpr (TP_SIZE == 2) {
            for (int64_t i = lo + tid; i < hi; i += 256) {
                float v = in_is_f32 ? pf[i] : bf16_to_f32(pb[i]);
                if (extra_before_ar && eb != nullptr) v += bf16_to_f32(eb[i]);
                v = det_add(v, __builtin_nontemporal_load(&local_b0[i]), lt1);
                if (!extra_before_ar && eb != nullptr) v = bf16_to_f32(f32_to_bf16_rne(v)) + bf16_to_f32(eb[i]);
                ob[i] = f32_to_bf16_rne(v);
            }
        } else {
            for (int64_t i = lo + tid; i < hi; i += 256) {
                float v = in_is_f32 ? pf[i] : bf16_to_f32(pb[i]);
                if (extra_before_ar && eb != nullptr) v += bf16_to_f32(eb[i]);
                v = det_add(v, __builtin_nontemporal_load(&local_b0[i]), lt1);
                __builtin_nontemporal_store(v, &p2_b1[i]);
                __builtin_nontemporal_store(v, &local_b0[i]);
            }
            xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, seq, 2ULL, static_cast<uint32_t>(nctas), hs);

            if constexpr (TP_SIZE == 4) {
                for (int64_t i = lo + tid; i < hi; i += 256) {
                    float v = det_add(__builtin_nontemporal_load(&local_b0[i]), __builtin_nontemporal_load(&local_b1[i]), lt2);
                    if (!extra_before_ar && eb != nullptr) v = bf16_to_f32(f32_to_bf16_rne(v)) + bf16_to_f32(eb[i]);
                    ob[i] = f32_to_bf16_rne(v);
                }
            } else {
                for (int64_t i = lo + tid; i < hi; i += 256) {
                    float v = det_add(__builtin_nontemporal_load(&local_b0[i]), __builtin_nontemporal_load(&local_b1[i]), lt2);
                    __builtin_nontemporal_store(v, &p3_b2[i]);
                    __builtin_nontemporal_store(v, &local_b1[i]);
                }
                xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, seq, 3ULL, static_cast<uint32_t>(nctas), hs);

                for (int64_t i = lo + tid; i < hi; i += 256) {
                    float v = det_add(__builtin_nontemporal_load(&local_b1[i]), __builtin_nontemporal_load(&local_b2[i]), lt3);
                    if (!extra_before_ar && eb != nullptr) v = bf16_to_f32(f32_to_bf16_rne(v)) + bf16_to_f32(eb[i]);
                    ob[i] = f32_to_bf16_rne(v);
                }
            }
        }
    }

    xgmi_pf_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq, static_cast<uint32_t>(nctas), hs);
}

// ============================================================================
// 3. Vectorized 16B uint4 Self-Describing Hypercube AllGather (0 g/C divisions!)
// ============================================================================
__device__ __forceinline__ void ag_write_row_u4(
    uint4* __restrict__ dst_u4, const uint4* __restrict__ src_u4,
    int32_t rk, int32_t tp_size, int32_t num_tokens, int32_t C8, int32_t gather_dim,
    int32_t tok_off, int32_t chunk_toks, bool src_is_nt, int bid, int nctas, int tid
) {
    if (gather_dim == 0) {
        const int64_t total8 = int64_t(chunk_toks) * C8;
        const int64_t lo8    = (int64_t(bid) * total8) / nctas;
        const int64_t hi8    = (int64_t(bid + 1) * total8) / nctas;
        uint4* dst = dst_u4 + (int64_t(rk) * int64_t(num_tokens) + int64_t(tok_off)) * C8;
        for (int64_t i = lo8 + tid; i < hi8; i += 256) {
            dst[i] = src_is_nt ? glc_load_u4(&src_u4[i]) : src_u4[i];
        }
    } else {
        // Zero integer divisions! Whole-token row loops with coalesced 16B uint4 bursts!
        const int64_t dst_row_stride8 = int64_t(tp_size) * C8;
        const int64_t rk_col_off8     = int64_t(rk) * C8;
        if (chunk_toks >= nctas) {
            for (int32_t lt = bid; lt < chunk_toks; lt += nctas) {
                const uint4* srow = src_u4 + int64_t(lt) * C8;
                uint4*       drow = dst_u4 + int64_t(tok_off + lt) * dst_row_stride8 + rk_col_off8;
                for (int32_t c = tid; c < C8; c += 256) {
                    drow[c] = src_is_nt ? glc_load_u4(&srow[c]) : srow[c];
                }
            }
        } else {
            for (int32_t lt = 0; lt < chunk_toks; ++lt) {
                const int32_t lo_c = int32_t((int64_t(bid) * C8) / nctas);
                const int32_t hi_c = int32_t((int64_t(bid + 1) * C8) / nctas);
                const uint4* srow  = src_u4 + int64_t(lt) * C8;
                uint4*       drow  = dst_u4 + int64_t(tok_off + lt) * dst_row_stride8 + rk_col_off8;
                for (int32_t c = lo_c + tid; c < hi_c; c += 256) {
                    drow[c] = src_is_nt ? glc_load_u4(&srow[c]) : srow[c];
                }
            }
        }
    }
}

template <int TP_SIZE>
__global__ __launch_bounds__(256)
void xgmi_allgather_vec_u4_kernel(
    uint16_t* __restrict__ local_b0, uint16_t* __restrict__ local_b1, uint16_t* __restrict__ local_b2,
    uint16_t* __restrict__ p1_b0,    uint16_t* __restrict__ p2_b1,    uint16_t* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev,
    int32_t my_rank,
    const uint4* __restrict__ src_u4,
    uint4*       __restrict__ dst_u4,
    int32_t num_tokens, int32_t C8, int32_t gather_dim,
    int32_t tok_off, int32_t chunk_toks, int32_t host_staged_i
) {
    // 16-byte header (8x uint16_t = 1 uint4) keeps ALL slice payloads 16B-aligned!
    constexpr int64_t kHdrU4 = 1;
    __shared__ uint64_t s_seq;
    __shared__ uint16_t s_ids[8];
    const int tid   = int(threadIdx.x);
    const int bid   = int(blockIdx.x);
    const int nctas = int(gridDim.x);
    const bool hs   = (host_staged_i != 0);

    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq = s_seq;

    xgmi_pf_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq, static_cast<uint32_t>(nctas), hs);

    const int64_t chunk8 = int64_t(chunk_toks) * C8;
    const int64_t lo8    = (int64_t(bid) * chunk8) / nctas;
    const int64_t hi8    = (int64_t(bid + 1) * chunk8) / nctas;

    const uint4* my_src = src_u4 + int64_t(tok_off) * C8;
    uint4* lb0_u4 = reinterpret_cast<uint4*>(local_b0) + kHdrU4;
    uint4* lb1_u4 = reinterpret_cast<uint4*>(local_b1) + kHdrU4;
    uint4* lb2_u4 = reinterpret_cast<uint4*>(local_b2) + kHdrU4;
    uint4* pb0_u4 = reinterpret_cast<uint4*>(p1_b0)    + kHdrU4;
    uint4* pb1_u4 = reinterpret_cast<uint4*>(p2_b1)    + kHdrU4;
    uint4* pb2_u4 = reinterpret_cast<uint4*>(p3_b2)    + kHdrU4;

    // Hop 0: simultaneously push my_src -> p1_b0 (16B coalesced bursts) AND write own slice -> dst_u4!
    if (bid == 0 && tid == 0) __builtin_nontemporal_store(uint16_t(my_rank), &p1_b0[0]);
    if (gather_dim == 0) {
        uint4* my_dst = dst_u4 + (int64_t(my_rank) * int64_t(num_tokens) + int64_t(tok_off)) * C8;
        int64_t i = lo8 + tid;
        for (; i + 3 * 256 < hi8; i += 4 * 256) {
            const uint4 a0 = my_src[i + 0 * 256], a1 = my_src[i + 1 * 256];
            const uint4 a2 = my_src[i + 2 * 256], a3 = my_src[i + 3 * 256];
            glc_slc_store_u4(&pb0_u4[i + 0 * 256], a0); my_dst[i + 0 * 256] = a0;
            glc_slc_store_u4(&pb0_u4[i + 1 * 256], a1); my_dst[i + 1 * 256] = a1;
            glc_slc_store_u4(&pb0_u4[i + 2 * 256], a2); my_dst[i + 2 * 256] = a2;
            glc_slc_store_u4(&pb0_u4[i + 3 * 256], a3); my_dst[i + 3 * 256] = a3;
        }
        for (; i < hi8; i += 256) {
            const uint4 a = my_src[i];
            glc_slc_store_u4(&pb0_u4[i], a);
            my_dst[i] = a;
        }
    } else {
        // Push p1_b0 FIRST (start xGMI transfer immediately), while writing dst_u4!
        int64_t i = lo8 + tid;
        for (; i + 3 * 256 < hi8; i += 4 * 256) {
            glc_slc_store_u4(&pb0_u4[i + 0 * 256], my_src[i + 0 * 256]);
            glc_slc_store_u4(&pb0_u4[i + 1 * 256], my_src[i + 1 * 256]);
            glc_slc_store_u4(&pb0_u4[i + 2 * 256], my_src[i + 2 * 256]);
            glc_slc_store_u4(&pb0_u4[i + 3 * 256], my_src[i + 3 * 256]);
        }
        for (; i < hi8; i += 256) glc_slc_store_u4(&pb0_u4[i], my_src[i]);
        ag_write_row_u4(dst_u4, my_src, my_rank, TP_SIZE, num_tokens, C8, 1, tok_off, chunk_toks, false, bid, nctas, tid);
    }
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, seq, 1ULL, static_cast<uint32_t>(nctas), hs);

    if (tid == 0) {
        s_ids[0] = uint16_t(my_rank);
        s_ids[1] = __builtin_nontemporal_load(&local_b0[0]);
    }
    __syncthreads();

    ag_write_row_u4(dst_u4, lb0_u4, int32_t(s_ids[1]), TP_SIZE, num_tokens, C8, gather_dim, tok_off, chunk_toks, true, bid, nctas, tid);

    if constexpr (TP_SIZE >= 4) {
        if (bid == 0 && tid < 2) __builtin_nontemporal_store(s_ids[tid], &p2_b1[tid]);
        for (int64_t i = lo8 + tid; i < hi8; i += 256) {
            glc_slc_store_u4(&pb1_u4[i], my_src[i]);
            glc_slc_store_u4(&pb1_u4[chunk8 + i], glc_load_u4(&lb0_u4[i]));
        }
        xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, seq, 2ULL, static_cast<uint32_t>(nctas), hs);

        if (tid < 2) s_ids[2 + tid] = __builtin_nontemporal_load(&local_b1[tid]);
        __syncthreads();

        for (int s = 0; s < 2; ++s) {
            ag_write_row_u4(dst_u4, lb1_u4 + int64_t(s) * chunk8, int32_t(s_ids[2 + s]),
                            TP_SIZE, num_tokens, C8, gather_dim, tok_off, chunk_toks, true, bid, nctas, tid);
        }
    }

    if constexpr (TP_SIZE >= 8) {
        if (bid == 0 && tid < 4) __builtin_nontemporal_store(s_ids[tid], &p3_b2[tid]);
        for (int64_t i = lo8 + tid; i < hi8; i += 256) {
            glc_slc_store_u4(&pb2_u4[i],              my_src[i]);
            glc_slc_store_u4(&pb2_u4[chunk8 + i],     glc_load_u4(&lb0_u4[i]));
            glc_slc_store_u4(&pb2_u4[2 * chunk8 + i], glc_load_u4(&lb1_u4[i]));
            glc_slc_store_u4(&pb2_u4[3 * chunk8 + i], glc_load_u4(&lb1_u4[chunk8 + i]));
        }
        xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, seq, 3ULL, static_cast<uint32_t>(nctas), hs);

        if (tid < 4) s_ids[4 + tid] = __builtin_nontemporal_load(&local_b2[tid]);
        __syncthreads();

        for (int s = 0; s < 4; ++s) {
            ag_write_row_u4(dst_u4, lb2_u4 + int64_t(s) * chunk8, int32_t(s_ids[4 + s]),
                            TP_SIZE, num_tokens, C8, gather_dim, tok_off, chunk_toks, true, bid, nctas, tid);
        }
    }

    xgmi_pf_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq, static_cast<uint32_t>(nctas), hs);
}

// Scalar fallback AllGather for unaligned pointers or odd C not divisible by 8
__device__ __forceinline__ void ag_write_slice_bf16(
    uint16_t* __restrict__ dst_bf16,
    int32_t rank_id, int32_t tp_size, int32_t num_tokens, int32_t C, int32_t gather_dim,
    int64_t elem_off, int64_t elem_cnt, const uint16_t* __restrict__ src_buf, int tid, int stride
) {
    if (gather_dim == 0) {
        uint16_t* dst = dst_bf16 + int64_t(rank_id) * int64_t(num_tokens) * C + elem_off;
        for (int64_t i = tid; i < elem_cnt; i += stride) dst[i] = src_buf[i];
    } else {
        for (int64_t i = tid; i < elem_cnt; i += stride) {
            const int64_t g = elem_off + i;
            const int64_t t = g / C;
            const int64_t c = g - t * C;
            dst_bf16[(t * tp_size + rank_id) * C + c] = src_buf[i];
        }
    }
}

template <int TP_SIZE>
__global__ __launch_bounds__(256)
void xgmi_allgather_chunked_kernel(
    uint16_t* __restrict__ local_b0, uint16_t* __restrict__ local_b1, uint16_t* __restrict__ local_b2,
    uint16_t* __restrict__ p1_b0,    uint16_t* __restrict__ p2_b1,    uint16_t* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev,
    int32_t my_rank,
    const uint16_t* __restrict__ src_bf16,
    uint16_t*       __restrict__ dst_bf16,
    int32_t num_tokens, int32_t C, int32_t gather_dim,
    int64_t elem_off, int64_t chunk_elems, int32_t host_staged_i
) {
    constexpr int64_t kHdr = 8;
    __shared__ uint64_t s_seq;
    __shared__ uint16_t s_ids[8];
    const int tid   = int(threadIdx.x);
    const int bid   = int(blockIdx.x);
    const int nctas = int(gridDim.x);
    const int gtid  = bid * 256 + tid;
    const int gstr  = nctas * 256;
    const bool hs   = (host_staged_i != 0);

    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq = s_seq;

    xgmi_pf_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq, static_cast<uint32_t>(nctas), hs);

    const uint16_t* my_src = src_bf16 + elem_off;
    ag_write_slice_bf16(dst_bf16, my_rank, TP_SIZE, num_tokens, C, gather_dim, elem_off, chunk_elems, my_src, gtid, gstr);

    if (gtid == 0) __builtin_nontemporal_store(uint16_t(my_rank), &p1_b0[0]);
    for (int64_t i = gtid; i < chunk_elems; i += gstr) {
        __builtin_nontemporal_store(my_src[i], &p1_b0[kHdr + i]);
    }
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, seq, 1ULL, static_cast<uint32_t>(nctas), hs);

    if (tid == 0) {
        s_ids[0] = uint16_t(my_rank);
        s_ids[1] = __builtin_nontemporal_load(&local_b0[0]);
    }
    __syncthreads();

    {
        const int32_t rk1 = int32_t(s_ids[1]);
        for (int64_t i = gtid; i < chunk_elems; i += gstr) {
            const uint16_t v = __builtin_nontemporal_load(&local_b0[kHdr + i]);
            if (gather_dim == 0) {
                dst_bf16[int64_t(rk1) * int64_t(num_tokens) * C + elem_off + i] = v;
            } else {
                const int64_t g = elem_off + i, t = g / C, c = g - t * C;
                dst_bf16[(t * TP_SIZE + rk1) * C + c] = v;
            }
        }
    }

    if constexpr (TP_SIZE >= 4) {
        if (gtid == 0) {
            __builtin_nontemporal_store(s_ids[0], &p2_b1[0]);
            __builtin_nontemporal_store(s_ids[1], &p2_b1[1]);
        }
        for (int64_t i = gtid; i < chunk_elems; i += gstr) {
            __builtin_nontemporal_store(my_src[i], &p2_b1[kHdr + i]);
            __builtin_nontemporal_store(__builtin_nontemporal_load(&local_b0[kHdr + i]), &p2_b1[kHdr + chunk_elems + i]);
        }
        xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, seq, 2ULL, static_cast<uint32_t>(nctas), hs);

        if (tid == 0) {
            s_ids[2] = __builtin_nontemporal_load(&local_b1[0]);
            s_ids[3] = __builtin_nontemporal_load(&local_b1[1]);
        }
        __syncthreads();

        for (int s = 0; s < 2; ++s) {
            const int32_t rk = int32_t(s_ids[2 + s]);
            for (int64_t i = gtid; i < chunk_elems; i += gstr) {
                const uint16_t v = __builtin_nontemporal_load(&local_b1[kHdr + int64_t(s) * chunk_elems + i]);
                if (gather_dim == 0) {
                    dst_bf16[int64_t(rk) * int64_t(num_tokens) * C + elem_off + i] = v;
                } else {
                    const int64_t g = elem_off + i, t = g / C, c = g - t * C;
                    dst_bf16[(t * TP_SIZE + rk) * C + c] = v;
                }
            }
        }
    }

    if constexpr (TP_SIZE >= 8) {
        if (gtid < 4) __builtin_nontemporal_store(s_ids[gtid], &p3_b2[gtid]);
        for (int64_t i = gtid; i < chunk_elems; i += gstr) {
            __builtin_nontemporal_store(my_src[i], &p3_b2[kHdr + i]);
            __builtin_nontemporal_store(__builtin_nontemporal_load(&local_b0[kHdr + i]), &p3_b2[kHdr + chunk_elems + i]);
            __builtin_nontemporal_store(__builtin_nontemporal_load(&local_b1[kHdr + i]), &p3_b2[kHdr + 2 * chunk_elems + i]);
            __builtin_nontemporal_store(__builtin_nontemporal_load(&local_b1[kHdr + chunk_elems + i]), &p3_b2[kHdr + 3 * chunk_elems + i]);
        }
        xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, seq, 3ULL, static_cast<uint32_t>(nctas), hs);

        if (tid < 4) s_ids[4 + tid] = __builtin_nontemporal_load(&local_b2[tid]);
        __syncthreads();

        for (int s = 0; s < 4; ++s) {
            const int32_t rk = int32_t(s_ids[4 + s]);
            for (int64_t i = gtid; i < chunk_elems; i += gstr) {
                const uint16_t v = __builtin_nontemporal_load(&local_b2[kHdr + int64_t(s) * chunk_elems + i]);
                if (gather_dim == 0) {
                    dst_bf16[int64_t(rk) * int64_t(num_tokens) * C + elem_off + i] = v;
                } else {
                    const int64_t g = elem_off + i, t = g / C, c = g - t * C;
                    dst_bf16[(t * TP_SIZE + rk) * C + c] = v;
                }
            }
        }
    }

    xgmi_pf_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq, static_cast<uint32_t>(nctas), hs);
}

// ============================================================================
// 4. Cross-TP Greedy Argmax Reduce (0ULL -> 0 guard, auto-resets local_best_u64!)
// ============================================================================
__global__ __launch_bounds__(256)
void argmax_tp1_kernel(uint64_t* __restrict__ local_best_u64, int32_t* __restrict__ out_token_ids, int32_t num_tokens) {
    const int t = int(blockIdx.x) * blockDim.x + int(threadIdx.x);
    if (t >= num_tokens) return;
    const uint64_t v = local_best_u64[t];
    local_best_u64[t] = 0ULL;
    out_token_ids[t] = (v == 0ULL) ? 0 : static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(v & 0xFFFFFFFFULL));
}

template <int TP_SIZE>
__global__ __launch_bounds__(256)
void xgmi_argmax_reduce_small_kernel(
    uint64_t* __restrict__ local_b0, uint64_t* __restrict__ local_b1, uint64_t* __restrict__ local_b2,
    uint64_t* __restrict__ p1_b0,    uint64_t* __restrict__ p2_b1,    uint64_t* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev,
    int64_t ring_slot_u64,
    uint64_t* __restrict__ local_best_u64,
    int32_t*  __restrict__ out_token_ids,
    int32_t num_tokens, int32_t host_staged_i
) {
    const int tid = int(threadIdx.x);
    const bool hs = (host_staged_i != 0);
    const uint64_t seq =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    const int64_t roff = int64_t(seq & 7ULL) * ring_slot_u64;

    uint64_t reg = 0ULL;
    if (tid < num_tokens) {
        reg = local_best_u64[tid];
        local_best_u64[tid] = 0ULL;
        glc_slc_store_u64(&p1_b0[roff + tid], reg);
    }
    wave_drain_vmcnt();
    __syncthreads();
    if (tid == 0) { xgmi_signal_uc64(&p1_flags[kU64Data0], seq, hs); xgmi_wait_ge_uc64(&local_flags[kU64Data0], seq, hs); }
    __syncthreads();
    if (tid < num_tokens) {
        const uint64_t b = glc_load_u64(&local_b0[roff + tid]);
        if (b > reg) reg = b;
    }

    if constexpr (TP_SIZE >= 4) {
        if (tid < num_tokens) glc_slc_store_u64(&p2_b1[roff + tid], reg);
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) { xgmi_signal_uc64(&p2_flags[kU64Data1], seq, hs); xgmi_wait_ge_uc64(&local_flags[kU64Data1], seq, hs); }
        __syncthreads();
        if (tid < num_tokens) {
            const uint64_t b = glc_load_u64(&local_b1[roff + tid]);
            if (b > reg) reg = b;
        }
    }
    if constexpr (TP_SIZE >= 8) {
        if (tid < num_tokens) glc_slc_store_u64(&p3_b2[roff + tid], reg);
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) { xgmi_signal_uc64(&p3_flags[kU64Data2], seq, hs); xgmi_wait_ge_uc64(&local_flags[kU64Data2], seq, hs); }
        __syncthreads();
        if (tid < num_tokens) {
            const uint64_t b = glc_load_u64(&local_b2[roff + tid]);
            if (b > reg) reg = b;
        }
    }

    if (tid == 0) {
        __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    if (tid < num_tokens) {
        out_token_ids[tid] = (reg == 0ULL) ? 0 : static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(reg & 0xFFFFFFFFULL));
    }
}

template <bool IS_HUB>
__global__ __launch_bounds__(256)
void xgmi_argmax_reduce_small_tree4_kernel(
    uint64_t* __restrict__ local_b0, uint64_t* __restrict__ local_b1, uint64_t* __restrict__ local_b2,
    uint64_t* __restrict__ p1_b0,    uint64_t* __restrict__ p2_b1,    uint64_t* __restrict__ p1_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags, uint64_t* __restrict__ p2_flags,
    uint64_t* __restrict__ seq_counter_dev,
    int64_t ring_slot_u64,
    uint64_t* __restrict__ local_best_u64,
    int32_t*  __restrict__ out_token_ids,
    int32_t num_tokens
) {
    __shared__ uint64_t s_seq;
    const int tid = int(threadIdx.x);
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    uint64_t reg = 0ULL;
    if (tid < num_tokens) { reg = local_best_u64[tid]; local_best_u64[tid] = 0ULL; }
    __syncthreads();
    const uint64_t seq = s_seq;
    const int64_t roff = int64_t(seq & 7ULL) * ring_slot_u64;

    if constexpr (!IS_HUB) {
        if (tid < num_tokens) glc_slc_store_u64(&p1_b0[roff + tid], reg);
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) { xgmi_signal_uc64(&p1_flags[kU64Data0], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data2], seq); }
        __syncthreads();
        if (tid < num_tokens) reg = glc_load_u64(&local_b2[roff + tid]);
    } else {
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data0], seq);
        __syncthreads();
        if (tid < num_tokens) {
            const uint64_t b = glc_load_u64(&local_b0[roff + tid]);
            if (b > reg) reg = b;
            glc_slc_store_u64(&p2_b1[roff + tid], reg);
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) { xgmi_signal_uc64(&p2_flags[kU64Data1], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data1], seq); }
        __syncthreads();
        if (tid < num_tokens) {
            const uint64_t b = glc_load_u64(&local_b1[roff + tid]);
            if (b > reg) reg = b;
            glc_slc_store_u64(&p1_b2[roff + tid], reg);
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data2], seq);
    }

    if (tid < num_tokens) {
        out_token_ids[tid] = (reg == 0ULL) ? 0 : static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(reg & 0xFFFFFFFFULL));
    }
    if (tid == 0) {
        __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

template <int TP_SIZE>
__global__ __launch_bounds__(256)
void xgmi_argmax_reduce_large_kernel(
    uint64_t* __restrict__ local_b0, uint64_t* __restrict__ local_b1, uint64_t* __restrict__ local_b2,
    uint64_t* __restrict__ p1_b0,    uint64_t* __restrict__ p2_b1,    uint64_t* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev,
    uint64_t* __restrict__ local_best_u64,
    int32_t*  __restrict__ out_token_ids,
    int32_t num_tokens, int32_t host_staged_i
) {
    __shared__ uint64_t s_seq;
    const int tid = int(threadIdx.x);
    const bool hs = (host_staged_i != 0);
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq = s_seq;

    xgmi_pf_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq, 1u, hs);

    for (int t = tid; t < num_tokens; t += 256) glc_slc_store_u64(&p1_b0[t], local_best_u64[t]);
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, seq, 1ULL, 1u, hs);

    if constexpr (TP_SIZE == 2) {
        for (int t = tid; t < num_tokens; t += 256) {
            uint64_t a = local_best_u64[t]; local_best_u64[t] = 0ULL;
            uint64_t b = glc_load_u64(&local_b0[t]);
            uint64_t best = (a >= b) ? a : b;
            out_token_ids[t] = (best == 0ULL) ? 0 : static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(best & 0xFFFFFFFFULL));
        }
    } else {
        for (int t = tid; t < num_tokens; t += 256) {
            uint64_t a = local_best_u64[t]; local_best_u64[t] = 0ULL;
            uint64_t b = glc_load_u64(&local_b0[t]);
            uint64_t s1 = (a >= b) ? a : b;
            glc_slc_store_u64(&p2_b1[t], s1);
            glc_slc_store_u64(&local_b0[t], s1);
        }
        xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, seq, 2ULL, 1u, hs);

        if constexpr (TP_SIZE == 4) {
            for (int t = tid; t < num_tokens; t += 256) {
                uint64_t a = glc_load_u64(&local_b0[t]), b = glc_load_u64(&local_b1[t]);
                uint64_t best = (a >= b) ? a : b;
                out_token_ids[t] = (best == 0ULL) ? 0 : static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(best & 0xFFFFFFFFULL));
            }
        } else {
            for (int t = tid; t < num_tokens; t += 256) {
                uint64_t a = glc_load_u64(&local_b0[t]), b = glc_load_u64(&local_b1[t]);
                uint64_t s2 = (a >= b) ? a : b;
                glc_slc_store_u64(&p3_b2[t], s2);
                glc_slc_store_u64(&local_b1[t], s2);
            }
            xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, seq, 3ULL, 1u, hs);
            for (int t = tid; t < num_tokens; t += 256) {
                uint64_t a = glc_load_u64(&local_b1[t]), b = glc_load_u64(&local_b2[t]);
                uint64_t best = (a >= b) ? a : b;
                out_token_ids[t] = (best == 0ULL) ? 0 : static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(best & 0xFFFFFFFFULL));
            }
        }
    }

    xgmi_pf_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq, 1u, hs);
}

// ============================================================================
// 5. Direct UVA P2P Copy BF16 (16B nontemporal vectorized + scalar tail)
// ============================================================================
__global__ __launch_bounds__(256)
void uva_p2p_copy_bf16_u4_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, int64_t n_u4) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + int64_t(threadIdx.x); i < n_u4; i += stride) {
        glc_slc_store_u4(&dst[i], src[i]);
    }
}

__global__ __launch_bounds__(256)
void uva_p2p_copy_bf16_scalar_kernel(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + int64_t(threadIdx.x); i < n; i += stride) {
        __builtin_nontemporal_store(src[i], &dst[i]);
    }
}

// ============================================================================
// 5b. Generic Fused xGMI AllReduce + Residual Add + RMSNorm (TP1/2/4/8)
//     - Zero intermediate HBM write of ar_out!
//     - Last-hop prefetch of res_in & norm_w hidden behind xGMI RTT!
//     - Supports Butterfly, Tree4 (100% 1-hop), FullMesh 1-Shot (1 RTT!),
//       in-place res_out == res_in, and norm_w == nullptr / normed_out == nullptr!
//     - 0-ULP bit-exact with unfused xgmi_allreduce + residual_add_rmsnorm_bf16!
// ============================================================================
template <int BLOCK_THR, int VEC_PASSES>
__device__ __forceinline__ void prefetch_res_rmsnorm_vec(
    int t, int tid, int dim8, bool do_norm,
    const uint4* __restrict__ res_in,
    const uint4* __restrict__ norm_w,
    uint4 res_reg[VEC_PASSES], uint4 nw_reg[VEC_PASSES]
) {
    const int64_t row8 = int64_t(t) * dim8;
    #pragma unroll
    for (int p = 0; p < VEC_PASSES; ++p) {
        const int idx8 = p * BLOCK_THR + tid;
        if (idx8 < dim8) {
            res_reg[p] = res_in[row8 + idx8];
            if (do_norm) nw_reg[p] = norm_w[idx8];
        }
    }
}

template <int BLOCK_THR, int VEC_PASSES>
__device__ __forceinline__ void fused_res_rmsnorm_epilogue_vec(
    float v[VEC_PASSES][8], int t, int tid, int dim, bool do_norm,
    bool extra_after_ar, const uint16_t* __restrict__ extra_bf16,
    const uint4 res_reg[VEC_PASSES], const uint4 nw_reg[VEC_PASSES],
    uint4* res_out, uint4* __restrict__ normed_out,
    float eps, float s_wave[BLOCK_THR / 64]
) {
    const int dim8 = dim >> 3;
    const int64_t row8 = int64_t(t) * dim8;
    const int64_t tok_base = int64_t(t) * dim;

    uint4 res_packed[VEC_PASSES];
    float lsq = 0.0f;

    #pragma unroll
    for (int p = 0; p < VEC_PASSES; ++p) {
        const int idx8 = p * BLOCK_THR + tid;
        if (idx8 < dim8) {
            if (extra_after_ar && extra_bf16 != nullptr) {
                float ex[8];
                unpack_u4_bf16_to_f32(reinterpret_cast<const uint4*>(extra_bf16 + tok_base)[idx8], ex);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[p][i] = bf16_to_f32(f32_to_bf16_rne(v[p][i])) + ex[i];
            }
            // Exact 0-ULP match with unfused xgmi_allreduce (BF16) + residual_add_rmsnorm_bf16:
            float rv[8], sum[8];
            unpack_u4_bf16_to_f32(res_reg[p], rv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float ar_b = bf16_to_f32(f32_to_bf16_rne(v[p][i]));
                sum[i] = rv[i] + ar_b;
            }
            res_packed[p] = pack_f32_to_u4_bf16(sum);
            res_out[row8 + idx8] = res_packed[p];
            if (do_norm) {
                float rn[8];
                unpack_u4_bf16_to_f32(res_packed[p], rn);
                #pragma unroll
                for (int i = 0; i < 8; ++i) lsq += rn[i] * rn[i];
            }
        }
    }

    if (do_norm) {
        const float inv_rms = rsqrtf(block_sum_det<BLOCK_THR>(lsq, s_wave) / float(dim) + eps);
        #pragma unroll
        for (int p = 0; p < VEC_PASSES; ++p) {
            const int idx8 = p * BLOCK_THR + tid;
            if (idx8 < dim8) {
                float rn[8], wn[8], y[8];
                unpack_u4_bf16_to_f32(res_packed[p], rn);
                unpack_u4_bf16_to_f32(nw_reg[p], wn);
                #pragma unroll
                for (int i = 0; i < 8; ++i) y[i] = (rn[i] * inv_rms) * wn[i];
                normed_out[row8 + idx8] = pack_f32_to_u4_bf16(y);
            }
        }
    }
}

template <int BLOCK_THR, int VEC_PASSES>
__global__ __launch_bounds__(BLOCK_THR)
void ar_res_rmsnorm_tp1_vec_kernel(
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const uint4* res_in, const uint4* __restrict__ norm_w,
    uint4* res_out, uint4* __restrict__ normed_out,
    int32_t num_tokens, int32_t dim, float eps
) {
    __shared__ float s_wave[BLOCK_THR / 64];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);
    const int dim8 = dim >> 3;
    const int64_t tok_base = int64_t(t) * dim;
    const bool do_norm = (norm_w != nullptr && normed_out != nullptr);

    float v[VEC_PASSES][8];
    uint4 res_reg[VEC_PASSES], nw_reg[VEC_PASSES];
    #pragma unroll
    for (int p = 0; p < VEC_PASSES; ++p) {
        const int idx8 = p * BLOCK_THR + tid;
        if (idx8 < dim8) load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, tok_base, idx8, v[p]);
    }
    prefetch_res_rmsnorm_vec<BLOCK_THR, VEC_PASSES>(t, tid, dim8, do_norm, res_in, norm_w, res_reg, nw_reg);
    fused_res_rmsnorm_epilogue_vec<BLOCK_THR, VEC_PASSES>(
        v, t, tid, dim, do_norm, (!extra_before_ar && extra_bf16 != nullptr), extra_bf16,
        res_reg, nw_reg, res_out, normed_out, eps, s_wave);
}

__global__ __launch_bounds__(256)
void ar_res_rmsnorm_tp1_generic_kernel(
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const uint16_t* res_in, const uint16_t* __restrict__ norm_w,
    uint16_t* res_out, uint16_t* __restrict__ normed_out,
    int32_t num_tokens, int32_t H, float eps
) {
    __shared__ float s_wave[4];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);
    const int64_t row_base = int64_t(t) * H;
    const bool do_norm = (norm_w != nullptr && normed_out != nullptr);
    float lsq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float ar = in_is_f32 ? static_cast<const float*>(partial_in)[row_base + d]
                             : bf16_to_f32(static_cast<const uint16_t*>(partial_in)[row_base + d]);
        if (extra_before_ar && extra_bf16 != nullptr) ar += bf16_to_f32(extra_bf16[row_base + d]);
        if (!extra_before_ar && extra_bf16 != nullptr) ar = bf16_to_f32(f32_to_bf16_rne(ar)) + bf16_to_f32(extra_bf16[row_base + d]);
        const float ar_b = bf16_to_f32(f32_to_bf16_rne(ar));
        const uint16_t rb = f32_to_bf16_rne(bf16_to_f32(res_in[row_base + d]) + ar_b);
        res_out[row_base + d] = rb;
        if (do_norm) { const float rf = bf16_to_f32(rb); lsq += rf * rf; }
    }
    if (do_norm) {
        const float inv_rms = rsqrtf(block_sum_256(lsq, s_wave) / float(H) + eps);
        for (int d = tid; d < H; d += 256) {
            normed_out[row_base + d] = f32_to_bf16_rne((bf16_to_f32(res_out[row_base + d]) * inv_rms) * bf16_to_f32(norm_w[d]));
        }
    }
}

// 1-CTA/token Ring Fused AR + Residual + RMSNorm (Butterfly TP2/4/8 + last-hop prefetch + BF16_HOP0!)
template <int TP_SIZE, bool SINGLE_TOK, int BLOCK_THR, int VEC_PASSES, bool BF16_HOP0>
__global__ __launch_bounds__(BLOCK_THR)
void xgmi_ar_res_rmsnorm_decode_vec_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask,
    int32_t dim, int64_t ring_dim,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const uint4* res_in, const uint4* __restrict__ norm_w,
    uint4* res_out, uint4* __restrict__ normed_out, float eps
) {
    __shared__ float s_wave[BLOCK_THR / 64];
    const int bid   = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int fslot = SINGLE_TOK ? 0 : cta_flag_slot(bid);
    const int tid   = int(threadIdx.x);
    const int dim8  = dim >> 3;
    const bool hs   = (lt_mask & kLtHostStaged) != 0u;
    const uint64_t seq =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    const int64_t tok_base  = int64_t(bid) * dim;
    const int64_t ring_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid) * ring_dim;
    const bool do_norm = (norm_w != nullptr && normed_out != nullptr);
    float v[VEC_PASSES][8];
    uint4 raw_bf16[VEC_PASSES], res_reg[VEC_PASSES], nw_reg[VEC_PASSES];

    // Hop 0
    #pragma unroll
    for (int p = 0; p < VEC_PASSES; ++p) {
        const int idx8 = p * BLOCK_THR + tid;
        if (idx8 < dim8) {
            if constexpr (BF16_HOP0) {
                raw_bf16[p] = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + tok_base)[idx8];
                glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + ring_base) + idx8, raw_bf16[p]);
            } else {
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, tok_base, idx8, v[p]);
                store_f32_8_uc(p1_b0, ring_base, idx8, v[p]);
            }
        }
    }
    wave_drain_vmcnt();
    __syncthreads();
    if constexpr (TP_SIZE == 2) {
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data0 + fslot], seq, hs);
        if constexpr (BF16_HOP0) {
            #pragma unroll
            for (int p = 0; p < VEC_PASSES; ++p) {
                const int idx8 = p * BLOCK_THR + tid;
                if (idx8 < dim8) unpack_u4_bf16_to_f32(raw_bf16[p], v[p]);
            }
        }
        prefetch_res_rmsnorm_vec<BLOCK_THR, VEC_PASSES>(bid, tid, dim8, do_norm, res_in, norm_w, res_reg, nw_reg);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fslot], seq, hs);
    } else {
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data0 + fslot], seq, hs);
        if constexpr (BF16_HOP0) {
            #pragma unroll
            for (int p = 0; p < VEC_PASSES; ++p) {
                const int idx8 = p * BLOCK_THR + tid;
                if (idx8 < dim8) unpack_u4_bf16_to_f32(raw_bf16[p], v[p]);
            }
        }
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fslot], seq, hs);
    }
    __syncthreads();
    {
        const bool lt1 = (lt_mask & 1u) != 0u;
        #pragma unroll
        for (int p = 0; p < VEC_PASSES; ++p) {
            const int idx8 = p * BLOCK_THR + tid;
            if (idx8 < dim8) {
                float pv[8];
                if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + ring_base) + idx8), pv);
                else                     load_f32_8_glc(local_b0, ring_base, idx8, pv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[p][i] = det_add(v[p][i], pv[i], lt1);
            }
        }
    }

    if constexpr (TP_SIZE >= 4) {
        #pragma unroll
        for (int p = 0; p < VEC_PASSES; ++p) {
            const int idx8 = p * BLOCK_THR + tid;
            if (idx8 < dim8) store_f32_8_uc(p2_b1, ring_base, idx8, v[p]);
        }
        wave_drain_vmcnt();
        __syncthreads();
        if constexpr (TP_SIZE == 4) {
            if (tid == 0) xgmi_signal_uc64(&p2_flags[kU64Data1 + fslot], seq, hs);
            prefetch_res_rmsnorm_vec<BLOCK_THR, VEC_PASSES>(bid, tid, dim8, do_norm, res_in, norm_w, res_reg, nw_reg);
            if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data1 + fslot], seq, hs);
        } else {
            if (tid == 0) { xgmi_signal_uc64(&p2_flags[kU64Data1 + fslot], seq, hs); xgmi_wait_ge_uc64(&local_flags[kU64Data1 + fslot], seq, hs); }
        }
        __syncthreads();
        const bool lt2 = (lt_mask & 2u) != 0u;
        #pragma unroll
        for (int p = 0; p < VEC_PASSES; ++p) {
            const int idx8 = p * BLOCK_THR + tid;
            if (idx8 < dim8) {
                float pv[8];
                load_f32_8_glc(local_b1, ring_base, idx8, pv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[p][i] = det_add(v[p][i], pv[i], lt2);
            }
        }
    }

    if constexpr (TP_SIZE >= 8) {
        #pragma unroll
        for (int p = 0; p < VEC_PASSES; ++p) {
            const int idx8 = p * BLOCK_THR + tid;
            if (idx8 < dim8) store_f32_8_uc(p3_b2, ring_base, idx8, v[p]);
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) xgmi_signal_uc64(&p3_flags[kU64Data2 + fslot], seq, hs);
        prefetch_res_rmsnorm_vec<BLOCK_THR, VEC_PASSES>(bid, tid, dim8, do_norm, res_in, norm_w, res_reg, nw_reg);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data2 + fslot], seq, hs);
        __syncthreads();
        const bool lt3 = (lt_mask & 4u) != 0u;
        #pragma unroll
        for (int p = 0; p < VEC_PASSES; ++p) {
            const int idx8 = p * BLOCK_THR + tid;
            if (idx8 < dim8) {
                float pv[8];
                load_f32_8_glc(local_b2, ring_base, idx8, pv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[p][i] = det_add(v[p][i], pv[i], lt3);
            }
        }
    }

    if constexpr (SINGLE_TOK) {
        if (tid == 0) {
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    fused_res_rmsnorm_epilogue_vec<BLOCK_THR, VEC_PASSES>(
        v, bid, tid, dim, do_norm, (!extra_before_ar && extra_bf16 != nullptr), extra_bf16,
        res_reg, nw_reg, res_out, normed_out, eps, s_wave);

    if constexpr (!SINGLE_TOK) {
        if (tid == 0) {
            uint32_t done = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64LocalDone), 1u,
                                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (done == static_cast<uint32_t>(gridDim.x)) {
                __hip_atomic_store(u32_ptr(local_flags, kU64LocalDone), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// 1-CTA/token TP=4 Tree4 Fused AR + Residual + RMSNorm (100% 1-hop + prefetch + Hub signals Leaf before epilogue!)
template <bool SINGLE_TOK, int BLOCK_THR, int VEC_PASSES, bool IS_HUB, bool BF16_HOP0>
__global__ __launch_bounds__(BLOCK_THR)
void xgmi_ar_res_rmsnorm_decode_tree4_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p1_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags, uint64_t* __restrict__ p2_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask,
    int32_t dim, int64_t ring_dim,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const uint4* res_in, const uint4* __restrict__ norm_w,
    uint4* res_out, uint4* __restrict__ normed_out, float eps
) {
    __shared__ uint64_t s_seq;
    __shared__ float s_wave[BLOCK_THR / 64];
    const int bid   = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int fslot = SINGLE_TOK ? 0 : cta_flag_slot(bid);
    const int tid   = int(threadIdx.x);
    const int dim8  = dim >> 3;
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    const int64_t tok_base = int64_t(bid) * dim;
    const bool do_norm = (norm_w != nullptr && normed_out != nullptr);
    float v[VEC_PASSES][8];
    uint4 raw_bf16[VEC_PASSES], res_reg[VEC_PASSES], nw_reg[VEC_PASSES];

    #pragma unroll
    for (int p = 0; p < VEC_PASSES; ++p) {
        const int idx8 = p * BLOCK_THR + tid;
        if (idx8 < dim8) {
            if constexpr (BF16_HOP0 && !IS_HUB) {
                raw_bf16[p] = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + tok_base)[idx8];
            } else {
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, tok_base, idx8, v[p]);
            }
        }
    }

    __syncthreads();
    const uint64_t seq = s_seq;
    const int64_t ring_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid) * ring_dim;

    if constexpr (!IS_HUB) {
        #pragma unroll
        for (int p = 0; p < VEC_PASSES; ++p) {
            const int idx8 = p * BLOCK_THR + tid;
            if (idx8 < dim8) {
                if constexpr (BF16_HOP0) glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + ring_base) + idx8, raw_bf16[p]);
                else                     store_f32_8_uc(p1_b0, ring_base, idx8, v[p]);
            }
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data0 + fslot], seq);
        prefetch_res_rmsnorm_vec<BLOCK_THR, VEC_PASSES>(bid, tid, dim8, do_norm, res_in, norm_w, res_reg, nw_reg);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data2 + fslot], seq);
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < VEC_PASSES; ++p) {
            const int idx8 = p * BLOCK_THR + tid;
            if (idx8 < dim8) load_f32_8_glc(local_b2, ring_base, idx8, v[p]);
        }
    } else {
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fslot], seq);
        __syncthreads();
        const bool lt1 = (lt_mask & 1u) != 0u;
        #pragma unroll
        for (int p = 0; p < VEC_PASSES; ++p) {
            const int idx8 = p * BLOCK_THR + tid;
            if (idx8 < dim8) {
                float pv[8];
                if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + ring_base) + idx8), pv);
                else                     load_f32_8_glc(local_b0, ring_base, idx8, pv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[p][i] = det_add(v[p][i], pv[i], lt1);
                store_f32_8_uc(p2_b1, ring_base, idx8, v[p]);
            }
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) xgmi_signal_uc64(&p2_flags[kU64Data1 + fslot], seq);
        prefetch_res_rmsnorm_vec<BLOCK_THR, VEC_PASSES>(bid, tid, dim8, do_norm, res_in, norm_w, res_reg, nw_reg);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data1 + fslot], seq);
        __syncthreads();
        const bool lt2 = (lt_mask & 2u) != 0u;
        #pragma unroll
        for (int p = 0; p < VEC_PASSES; ++p) {
            const int idx8 = p * BLOCK_THR + tid;
            if (idx8 < dim8) {
                float pv[8];
                load_f32_8_glc(local_b1, ring_base, idx8, pv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[p][i] = det_add(v[p][i], pv[i], lt2);
                store_f32_8_uc(p1_b2, ring_base, idx8, v[p]);
            }
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data2 + fslot], seq);
    }

    fused_res_rmsnorm_epilogue_vec<BLOCK_THR, VEC_PASSES>(
        v, bid, tid, dim, do_norm, (!extra_before_ar && extra_bf16 != nullptr), extra_bf16,
        res_reg, nw_reg, res_out, normed_out, eps, s_wave);

    if constexpr (SINGLE_TOK) {
        if (tid == 0) {
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        __syncthreads();
        if (tid == 0) {
            uint32_t done = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64LocalDone), 1u,
                                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (done == static_cast<uint32_t>(gridDim.x)) {
                __hip_atomic_store(u32_ptr(local_flags, kU64LocalDone), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// 1-Shot FullMesh Fused AR + Residual + RMSNorm (1 RTT + overlapped prefetch!)
template <int TP_SIZE, bool SINGLE_TOK, int BLOCK_THR, int VEC_PASSES, bool BF16_HOP0>
__global__ __launch_bounds__(BLOCK_THR)
void xgmi_ar_res_rmsnorm_decode_fullmesh_kernel(
    PeerPtrTable8 tbl, int32_t my_rank,
    uint64_t* __restrict__ seq_counter_dev,
    int32_t dim, int64_t ring_dim,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const uint4* res_in, const uint4* __restrict__ norm_w,
    uint4* res_out, uint4* __restrict__ normed_out, float eps
) {
    __shared__ uint64_t s_seq;
    __shared__ float s_wave[BLOCK_THR / 64];
    const int bid  = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int dim8 = dim >> 3;
    uint64_t* local_flags = select_peer8(tbl.flags, my_rank);
    float*    local_b0    = static_cast<float*>(select_peer8(tbl.b0, my_rank));
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    const int64_t tok_base = int64_t(bid) * dim;
    const bool do_norm = (norm_w != nullptr && normed_out != nullptr);
    float v[VEC_PASSES][8];
    uint4 raw_bf16[VEC_PASSES], res_reg[VEC_PASSES], nw_reg[VEC_PASSES];

    #pragma unroll
    for (int p = 0; p < VEC_PASSES; ++p) {
        const int idx8 = p * BLOCK_THR + tid;
        if (idx8 < dim8) {
            if constexpr (BF16_HOP0) {
                raw_bf16[p] = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + tok_base)[idx8];
            } else {
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, tok_base, idx8, v[p]);
            }
        }
    }

    __syncthreads();
    const uint64_t seq = s_seq;
    const int64_t slot_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid * TP_SIZE) * ring_dim;

    #pragma unroll
    for (int d = 0; d < TP_SIZE; ++d) {
        if (d != my_rank) {
            float* dst_b0 = static_cast<float*>(select_peer8(tbl.b0, d));
            const int64_t dst_off = slot_base + int64_t(my_rank) * ring_dim;
            #pragma unroll
            for (int p = 0; p < VEC_PASSES; ++p) {
                const int idx8 = p * BLOCK_THR + tid;
                if (idx8 < dim8) {
                    if constexpr (BF16_HOP0) glc_slc_store_u4(reinterpret_cast<uint4*>(dst_b0 + dst_off) + idx8, raw_bf16[p]);
                    else                     store_f32_8_uc(dst_b0, dst_off, idx8, v[p]);
                }
            }
        }
    }
    if constexpr (BF16_HOP0) {
        #pragma unroll
        for (int p = 0; p < VEC_PASSES; ++p) {
            const int idx8 = p * BLOCK_THR + tid;
            if (idx8 < dim8) unpack_u4_bf16_to_f32(raw_bf16[p], v[p]);
        }
    }
    wave_drain_vmcnt();
    __syncthreads();

    if (tid < TP_SIZE && tid != my_rank) {
        uint64_t* dst_fl = select_peer8(tbl.flags, tid);
        xgmi_signal_uc64(&dst_fl[kU64Data0 + fullmesh_flag_slot<TP_SIZE, SINGLE_TOK>(bid, my_rank)], seq);
    }
    prefetch_res_rmsnorm_vec<BLOCK_THR, VEC_PASSES>(bid, tid, dim8, do_norm, res_in, norm_w, res_reg, nw_reg);
    if (tid < TP_SIZE && tid != my_rank) {
        xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fullmesh_flag_slot<TP_SIZE, SINGLE_TOK>(bid, tid)], seq);
    }
    __syncthreads();

    #pragma unroll
    for (int p = 0; p < VEC_PASSES; ++p) {
        const int idx8 = p * BLOCK_THR + tid;
        if (idx8 < dim8) {
            auto load_rank = [&](int rk, float out[8]) {
                if (rk == my_rank) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) out[i] = v[p][i];
                } else {
                    const int64_t roff = slot_base + int64_t(rk) * ring_dim;
                    if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + roff) + idx8), out);
                    else                     load_f32_8_glc(local_b0, roff, idx8, out);
                }
            };
            float r0[8], r1[8], r2[8], r3[8];
            load_rank(0, r0); load_rank(1, r1); load_rank(2, r2); load_rank(3, r3);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[p][i] = (r0[i] + r1[i]) + (r2[i] + r3[i]);
            if constexpr (TP_SIZE == 8) {
                float r4[8], r5[8], r6[8], r7[8];
                load_rank(4, r4); load_rank(5, r5); load_rank(6, r6); load_rank(7, r7);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[p][i] = v[p][i] + ((r4[i] + r5[i]) + (r6[i] + r7[i]));
            }
        }
    }

    fused_res_rmsnorm_epilogue_vec<BLOCK_THR, VEC_PASSES>(
        v, bid, tid, dim, do_norm, (!extra_before_ar && extra_bf16 != nullptr), extra_bf16,
        res_reg, nw_reg, res_out, normed_out, eps, s_wave);

    if constexpr (SINGLE_TOK) {
        if (tid == 0) {
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        __syncthreads();
        if (tid == 0) {
            uint32_t done = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64LocalDone), 1u,
                                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (done == static_cast<uint32_t>(gridDim.x)) {
                __hip_atomic_store(u32_ptr(local_flags, kU64LocalDone), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// Multi-CTA Prefill Fused AR + Residual + RMSNorm (vectorized 16B, 100% safe for res_out == res_in!)
template <int TP_SIZE, bool BF16_HOP0>
__global__ __launch_bounds__(256)
void xgmi_ar_res_rmsnorm_prefill_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const uint16_t* res_in, const uint16_t* __restrict__ norm_w,
    uint16_t* res_out, uint16_t* __restrict__ normed_out,
    int32_t tok_off, int32_t chunk_toks, int32_t H, float eps
) {
    __shared__ uint64_t s_seq;
    __shared__ float s_wave[4];
    const int tid   = int(threadIdx.x);
    const int bid   = int(blockIdx.x);
    const int nctas = int(gridDim.x);
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq = s_seq;
    const bool hs      = (lt_mask & kLtHostStaged) != 0u;

    xgmi_pf_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq, static_cast<uint32_t>(nctas), hs);

    const int64_t elem_off    = int64_t(tok_off) * H;
    const int64_t chunk_elems = int64_t(chunk_toks) * H;
    const bool lt1 = (lt_mask & 1u) != 0u, lt2 = (lt_mask & 2u) != 0u, lt3 = (lt_mask & 4u) != 0u;
    const bool do_norm = (norm_w != nullptr && normed_out != nullptr);
    const bool vec8 = ((H & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(partial_in) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(res_in) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(res_out) & 15u) == 0u) &&
                      (!do_norm || (((reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u) &&
                                    ((reinterpret_cast<uintptr_t>(normed_out) & 15u) == 0u))) &&
                      (extra_bf16 == nullptr || (reinterpret_cast<uintptr_t>(extra_bf16) & 15u) == 0u);

    if (vec8) {
        const int64_t n8  = chunk_elems >> 3;
        const int64_t lo8 = (int64_t(bid) * n8) / nctas;
        const int64_t hi8 = (int64_t(bid + 1) * n8) / nctas;

        // Hop 0 -> p1_b0
        for (int64_t i = lo8 + tid; i < hi8; i += 256) {
            if constexpr (BF16_HOP0) {
                glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0) + i,
                                 reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + elem_off)[i]);
            } else {
                float v[8];
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, elem_off, int(i), v);
                store_f32_8_uc(p1_b0, 0, int(i), v);
            }
        }
        xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, seq, 1ULL, static_cast<uint32_t>(nctas), hs);

        if constexpr (TP_SIZE >= 4) {
            for (int64_t i = lo8 + tid; i < hi8; i += 256) {
                float v[8], pv[8];
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, elem_off, int(i), v);
                if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0) + i), pv);
                else                     load_f32_8_glc(local_b0, 0, int(i), pv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = det_add(v[k], pv[k], lt1);
                store_f32_8_uc(p2_b1, 0, int(i), v);
                store_f32_8_uc(local_b0, 0, int(i), v);
            }
            xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, seq, 2ULL, static_cast<uint32_t>(nctas), hs);
        }
        if constexpr (TP_SIZE >= 8) {
            for (int64_t i = lo8 + tid; i < hi8; i += 256) {
                float a[8], b[8];
                load_f32_8_glc(local_b0, 0, int(i), a);
                load_f32_8_glc(local_b1, 0, int(i), b);
                #pragma unroll
                for (int k = 0; k < 8; ++k) a[k] = det_add(a[k], b[k], lt2);
                store_f32_8_uc(p3_b2, 0, int(i), a);
                store_f32_8_uc(local_b1, 0, int(i), a);
            }
            xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, seq, 3ULL, static_cast<uint32_t>(nctas), hs);
        }

        // Fused vectorized per-token Residual + RMSNorm epilogue
        const int H8 = H >> 3;
        const uint4* ri4 = reinterpret_cast<const uint4*>(res_in);
        const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
        const uint4* eb4 = reinterpret_cast<const uint4*>(extra_bf16);
        uint4* ro4 = reinterpret_cast<uint4*>(res_out);
        uint4* no4 = reinterpret_cast<uint4*>(normed_out);

        for (int32_t lt = bid; lt < chunk_toks; lt += nctas) {
            const int32_t t = tok_off + lt;
            const int64_t row8   = int64_t(t) * H8;
            const int64_t lrow8  = int64_t(lt) * H8;
            float lsq = 0.0f;
            for (int i8 = tid; i8 < H8; i8 += 256) {
                float ar[8], pv[8];
                if constexpr (TP_SIZE == 2) {
                    load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * H, i8, ar);
                    if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0) + lrow8 + i8), pv);
                    else                     load_f32_8_glc(local_b0, int64_t(lt) * H, i8, pv);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) ar[k] = det_add(ar[k], pv[k], lt1);
                } else if constexpr (TP_SIZE == 4) {
                    load_f32_8_glc(local_b0, int64_t(lt) * H, i8, ar);
                    load_f32_8_glc(local_b1, int64_t(lt) * H, i8, pv);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) ar[k] = det_add(ar[k], pv[k], lt2);
                } else {
                    load_f32_8_glc(local_b1, int64_t(lt) * H, i8, ar);
                    load_f32_8_glc(local_b2, int64_t(lt) * H, i8, pv);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) ar[k] = det_add(ar[k], pv[k], lt3);
                }
                if (!extra_before_ar && eb4 != nullptr) {
                    float ex[8]; unpack_u4_bf16_to_f32(eb4[row8 + i8], ex);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) ar[k] = bf16_to_f32(f32_to_bf16_rne(ar[k])) + ex[k];
                }
                float rv[8], sum[8];
                unpack_u4_bf16_to_f32(ri4[row8 + i8], rv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) sum[k] = rv[k] + bf16_to_f32(f32_to_bf16_rne(ar[k]));
                const uint4 rp = pack_f32_to_u4_bf16(sum);
                ro4[row8 + i8] = rp;
                if (do_norm) {
                    float rn[8]; unpack_u4_bf16_to_f32(rp, rn);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) lsq += rn[k] * rn[k];
                }
            }
            if (do_norm) {
                const float inv_rms = rsqrtf(block_sum_256(lsq, s_wave) / float(H) + eps);
                for (int i8 = tid; i8 < H8; i8 += 256) {
                    float rn[8], wn[8], y[8];
                    unpack_u4_bf16_to_f32(ro4[row8 + i8], rn);
                    unpack_u4_bf16_to_f32(nw4[i8], wn);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) y[k] = (rn[k] * inv_rms) * wn[k];
                    no4[row8 + i8] = pack_f32_to_u4_bf16(y);
                }
            }
            __syncthreads();
        }
    } else {
        const int64_t lo = (int64_t(bid) * chunk_elems) / nctas;
        const int64_t hi = (int64_t(bid + 1) * chunk_elems) / nctas;
        const float*    pf = static_cast<const float*>(partial_in) + elem_off;
        const uint16_t* pb = static_cast<const uint16_t*>(partial_in) + elem_off;
        const uint16_t* eb = (extra_bf16 != nullptr) ? (extra_bf16 + elem_off) : nullptr;

        for (int64_t i = lo + tid; i < hi; i += 256) {
            float v = in_is_f32 ? pf[i] : bf16_to_f32(pb[i]);
            if (extra_before_ar && eb != nullptr) v += bf16_to_f32(eb[i]);
            __builtin_nontemporal_store(v, &p1_b0[i]);
        }
        xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, seq, 1ULL, static_cast<uint32_t>(nctas), hs);

        if constexpr (TP_SIZE >= 4) {
            for (int64_t i = lo + tid; i < hi; i += 256) {
                float v = in_is_f32 ? pf[i] : bf16_to_f32(pb[i]);
                if (extra_before_ar && eb != nullptr) v += bf16_to_f32(eb[i]);
                v = det_add(v, __builtin_nontemporal_load(&local_b0[i]), lt1);
                __builtin_nontemporal_store(v, &p2_b1[i]);
                __builtin_nontemporal_store(v, &local_b0[i]);
            }
            xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, seq, 2ULL, static_cast<uint32_t>(nctas), hs);
        }
        if constexpr (TP_SIZE >= 8) {
            for (int64_t i = lo + tid; i < hi; i += 256) {
                float v = det_add(__builtin_nontemporal_load(&local_b0[i]), __builtin_nontemporal_load(&local_b1[i]), lt2);
                __builtin_nontemporal_store(v, &p3_b2[i]);
                __builtin_nontemporal_store(v, &local_b1[i]);
            }
            xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, seq, 3ULL, static_cast<uint32_t>(nctas), hs);
        }

        for (int32_t lt = bid; lt < chunk_toks; lt += nctas) {
            const int32_t t = tok_off + lt;
            const int64_t row_base  = int64_t(t) * H;
            const int64_t lrow_base = int64_t(lt) * H;
            float lsq = 0.0f;
            for (int d = tid; d < H; d += 256) {
                float ar = 0.0f;
                if constexpr (TP_SIZE == 2) {
                    float v = in_is_f32 ? static_cast<const float*>(partial_in)[row_base + d]
                                        : bf16_to_f32(static_cast<const uint16_t*>(partial_in)[row_base + d]);
                    if (extra_before_ar && extra_bf16 != nullptr) v += bf16_to_f32(extra_bf16[row_base + d]);
                    ar = det_add(v, __builtin_nontemporal_load(&local_b0[lrow_base + d]), lt1);
                } else if constexpr (TP_SIZE == 4) {
                    ar = det_add(__builtin_nontemporal_load(&local_b0[lrow_base + d]),
                                 __builtin_nontemporal_load(&local_b1[lrow_base + d]), lt2);
                } else {
                    ar = det_add(__builtin_nontemporal_load(&local_b1[lrow_base + d]),
                                 __builtin_nontemporal_load(&local_b2[lrow_base + d]), lt3);
                }
                if (!extra_before_ar && extra_bf16 != nullptr) {
                    ar = bf16_to_f32(f32_to_bf16_rne(ar)) + bf16_to_f32(extra_bf16[row_base + d]);
                }
                const uint16_t rb = f32_to_bf16_rne(bf16_to_f32(res_in[row_base + d]) + bf16_to_f32(f32_to_bf16_rne(ar)));
                res_out[row_base + d] = rb;
                if (do_norm) { const float rf = bf16_to_f32(rb); lsq += rf * rf; }
            }
            if (do_norm) {
                const float inv_rms = rsqrtf(block_sum_256(lsq, s_wave) / float(H) + eps);
                for (int d = tid; d < H; d += 256) {
                    normed_out[row_base + d] = f32_to_bf16_rne((bf16_to_f32(res_out[row_base + d]) * inv_rms) * bf16_to_f32(norm_w[d]));
                }
            }
            __syncthreads();
        }
    }

    xgmi_pf_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq, static_cast<uint32_t>(nctas), hs);
}

// ============================================================================
// 6. Fused xGMI AR + Optional Piggyback Latent AR/Norm + 3-Stream Wide Residual
//    (AND #173 Single-Stream Residual Mode when write_logit==nullptr && retention_logit==nullptr!)
// ============================================================================
template <bool HAS_LATENT>
__device__ __forceinline__ void prefetch_wide_epilogue_3072(
    int t, int tid,
    bool single_stream,
    const uint4* __restrict__ streams_in,
    bool do_read1, const uint4* __restrict__ norm_w1,
    bool do_read2, const uint4* __restrict__ norm_w2,
    bool do_lat_norm, const uint16_t* __restrict__ latent_norm_w,
    uint4 si_reg[3], uint4& nw1_reg, uint4& nw2_reg, float lnw_reg[12]
) {
    if (!HAS_LATENT || tid < 384) {
        if (single_stream) {
            si_reg[0] = streams_in[int64_t(t) * 384LL + tid];
        } else {
            const uint4* sb = streams_in + int64_t(t) * (3LL * 384LL);
            si_reg[0] = sb[0 * 384 + tid];
            si_reg[1] = sb[1 * 384 + tid];
            si_reg[2] = sb[2 * 384 + tid];
        }
        if (do_read1) nw1_reg = norm_w1[tid];
        if (do_read2) nw2_reg = norm_w2[tid];
    } else if constexpr (HAS_LATENT) {
        if (do_lat_norm) load_bf16_12(latent_norm_w, tid - 384, lnw_reg);
    }
}

template <bool HAS_LATENT>
__device__ __forceinline__ void fused_wide_epilogue_3072(
    const float v_main[8], const float v_lat[12],
    int t, int tid,
    bool single_stream,
    bool extra_after_ar, const uint16_t* __restrict__ extra_bf16,
    const uint4 si_reg[3], const uint4 nw1_reg, const uint4 nw2_reg, const float lnw_reg[12],
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ retention_logit,
    uint4* __restrict__ streams_out,
    bool do_read1, const uint16_t* __restrict__ read_logit1, uint4* __restrict__ out1_bf16,
    bool do_read2, const uint16_t* __restrict__ read_logit2, uint4* __restrict__ out2_bf16,
    bool do_lat_norm, uint16_t* __restrict__ latent_out_bf16,
    float max_forget, float eps, float s_wave1[6], float s_wave2[6]
) {
    // Keep x1/x2 packed as BF16 uint4 across __syncthreads() & unpack nw1/nw2 after sync -> -24 VGPRs, 0 spills, 0-ULP bit-exact!
    uint4 x1_u4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 x2_u4 = make_uint4(0u, 0u, 0u, 0u);

    if (!HAS_LATENT || tid < 384) {
        float u[8];
        if (extra_after_ar && extra_bf16 != nullptr) {
            float ex[8];
            unpack_u4_bf16_to_f32(reinterpret_cast<const uint4*>(extra_bf16 + int64_t(t) * 3072LL)[tid], ex);
            #pragma unroll
            for (int i = 0; i < 8; ++i) u[i] = bf16_to_f32(f32_to_bf16_rne(v_main[i])) + ex[i];
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) u[i] = v_main[i];
        }

        const int wave = tid >> 6;
        const int lane = tid & 63;

        if (single_stream) {
            // #173 MTP single-stream residual mode: streams_out[t] = bf16(streams_in[t] + u)
            float sv[8], nv[8];
            unpack_u4_bf16_to_f32(si_reg[0], sv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) nv[i] = sv[i] + u[i];
            const uint4 packed = pack_f32_to_u4_bf16(nv);
            streams_out[int64_t(t) * 384LL + tid] = packed;

            if (do_read1 || do_read2) {
                x1_u4 = packed;
                x2_u4 = packed;
                float rb[8];
                unpack_u4_bf16_to_f32(packed, rb);
                float sq = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) sq += rb[i] * rb[i];
                const float ws = warp_sum_f32(sq);
                if (do_read1 && lane == 0) s_wave1[wave] = ws;
                if (do_read2 && lane == 0) s_wave2[wave] = ws;
            }
        } else {
            float wf[3], retf[3];
            load_write_ret_factors(write_logit, retention_logit, max_forget, wf, retf);

            float ns[3][8];
            uint4* so_base = streams_out + int64_t(t) * (3LL * 384LL);
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                float sv[8], nv[8];
                unpack_u4_bf16_to_f32(si_reg[s], sv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) nv[i] = fmaf(u[i], wf[s], sv[i] * retf[s]);
                const uint4 packed = pack_f32_to_u4_bf16(nv);
                so_base[s * 384 + tid] = packed;
                if (do_read1 || do_read2) unpack_u4_bf16_to_f32(packed, ns[s]);
            }

            if (do_read1) {
                float rf1[3], tmp[8];
                load_read_factors(read_logit1, rf1);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    tmp[i] = fmaf(rf1[2], ns[2][i], fmaf(rf1[1], ns[1][i], rf1[0] * ns[0][i]));
                }
                x1_u4 = pack_f32_to_u4_bf16(tmp);
                unpack_u4_bf16_to_f32(x1_u4, tmp);
                float sq1 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) sq1 += tmp[i] * tmp[i];
                const float ws1 = warp_sum_f32(sq1);
                if (lane == 0) s_wave1[wave] = ws1;
            }
            if (do_read2) {
                float rf2[3], tmp[8];
                load_read_factors(read_logit2, rf2);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    tmp[i] = fmaf(rf2[2], ns[2][i], fmaf(rf2[1], ns[1][i], rf2[0] * ns[0][i]));
                }
                x2_u4 = pack_f32_to_u4_bf16(tmp);
                unpack_u4_bf16_to_f32(x2_u4, tmp);
                float sq2 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) sq2 += tmp[i] * tmp[i];
                const float ws2 = warp_sum_f32(sq2);
                if (lane == 0) s_wave2[wave] = ws2;
            }
        }
    } else if constexpr (HAS_LATENT) {
        if (latent_out_bf16 != nullptr) {
            const int lane = tid - 384;
            float z[12];
            float lsq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 12; ++i) {
                const float zb = bf16_to_f32(f32_to_bf16_rne(v_lat[i]));
                z[i] = zb; lsq += zb * zb;
            }
            if (do_lat_norm) {
                const float inv_rms = rsqrtf(warp_sum_f32(lsq) * (1.0f / 768.0f) + eps);
                #pragma unroll
                for (int i = 0; i < 12; ++i) z[i] = (z[i] * inv_rms) * lnw_reg[i];
            }
            store_bf16_12(latent_out_bf16 + int64_t(t) * 768LL, lane, z);
        }
    }

    if (do_read1 || do_read2) {
        __syncthreads();
        if (!HAS_LATENT || tid < 384) {
            const int64_t row_off = int64_t(t) * 384LL + tid;
            if (do_read1) {
                const float inv1 = rsqrtf(sum6_deterministic(s_wave1) * (1.0f / 3072.0f) + eps);
                float x1[8], nw1[8], y1[8];
                unpack_u4_bf16_to_f32(x1_u4, x1);
                unpack_u4_bf16_to_f32(nw1_reg, nw1);
                #pragma unroll
                for (int i = 0; i < 8; ++i) y1[i] = (x1[i] * inv1) * nw1[i];
                out1_bf16[row_off] = pack_f32_to_u4_bf16(y1);
            }
            if (do_read2) {
                const float inv2 = rsqrtf(sum6_deterministic(s_wave2) * (1.0f / 3072.0f) + eps);
                float x2[8], nw2[8], y2[8];
                unpack_u4_bf16_to_f32(x2_u4, x2);
                unpack_u4_bf16_to_f32(nw2_reg, nw2);
                #pragma unroll
                for (int i = 0; i < 8; ++i) y2[i] = (x2[i] * inv2) * nw2[i];
                out2_bf16[row_off] = pack_f32_to_u4_bf16(y2);
            }
        }
    }
}

template <bool HAS_LATENT>
__global__ __launch_bounds__(HAS_LATENT ? 448 : 384)
void wide_tp1_fused_3072_kernel(
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const float* __restrict__ latent_partial_f32, const uint16_t* __restrict__ latent_norm_w,
    uint16_t* __restrict__ latent_out_bf16,
    const uint4* __restrict__ streams_in,
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ retention_logit,
    uint4* __restrict__ streams_out,
    const uint16_t* __restrict__ read_logit1, const uint4* __restrict__ norm_w1, uint4* __restrict__ out1_bf16,
    const uint16_t* __restrict__ read_logit2, const uint4* __restrict__ norm_w2, uint4* __restrict__ out2_bf16,
    int32_t num_tokens, float max_forget, float eps
) {
    __shared__ float s_wave1[6], s_wave2[6];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    const bool single_stream = (write_logit == nullptr && retention_logit == nullptr);
    const bool do_read1      = (norm_w1 != nullptr && out1_bf16 != nullptr && (single_stream || read_logit1 != nullptr));
    const bool do_read2      = (norm_w2 != nullptr && out2_bf16 != nullptr && (single_stream || read_logit2 != nullptr));
    const bool do_lat_norm   = HAS_LATENT && (latent_norm_w != nullptr && latent_out_bf16 != nullptr);

    float v_main[8], v_lat[12], lnw_reg[12];
    uint4 si_reg[3], nw1_reg = make_uint4(0, 0, 0, 0), nw2_reg = make_uint4(0, 0, 0, 0);

    if (!HAS_LATENT || tid < 384) load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * 3072LL, tid, v_main);
    else if constexpr (HAS_LATENT) load_latent_12_f32(latent_partial_f32, int64_t(t) * 768LL, tid - 384, v_lat);

    prefetch_wide_epilogue_3072<HAS_LATENT>(
        t, tid, single_stream, streams_in, do_read1, norm_w1, do_read2, norm_w2,
        do_lat_norm, latent_norm_w, si_reg, nw1_reg, nw2_reg, lnw_reg);
    fused_wide_epilogue_3072<HAS_LATENT>(
        v_main, v_lat, t, tid, single_stream, (extra_before_ar == 0 && extra_bf16 != nullptr), extra_bf16,
        si_reg, nw1_reg, nw2_reg, lnw_reg, write_logit, retention_logit, streams_out,
        do_read1, read_logit1, out1_bf16, do_read2, read_logit2, out2_bf16,
        do_lat_norm, latent_out_bf16, max_forget, eps, s_wave1, s_wave2);
}

// 1-CTA/token Ring Wide AR (T <= 64, Butterfly TP=2/4/8, lossless BF16_HOP0 + overlapped unpack/prefetch!)
template <int TP_SIZE, bool SINGLE_TOK, bool HAS_LATENT, bool BF16_HOP0>
__global__ __launch_bounds__(HAS_LATENT ? 448 : 384)
void xgmi_ar_wide_decode_3072_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask, int64_t ring_dim,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const float* __restrict__ latent_partial_f32, const uint16_t* __restrict__ latent_norm_w,
    uint16_t* __restrict__ latent_out_bf16,
    const uint4* __restrict__ streams_in,
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ retention_logit,
    uint4* __restrict__ streams_out,
    const uint16_t* __restrict__ read_logit1, const uint4* __restrict__ norm_w1, uint4* __restrict__ out1_bf16,
    const uint16_t* __restrict__ read_logit2, const uint4* __restrict__ norm_w2, uint4* __restrict__ out2_bf16,
    float max_forget, float eps
) {
    __shared__ float s_wave1[6], s_wave2[6];
    const int bid   = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int fslot = SINGLE_TOK ? 0 : cta_flag_slot(bid);
    const int tid   = int(threadIdx.x);
    const bool hs   = (lt_mask & kLtHostStaged) != 0u;
    const uint64_t seq =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    const int64_t ring_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid) * ring_dim;

    const bool single_stream = (write_logit == nullptr && retention_logit == nullptr);
    const bool do_read1      = (norm_w1 != nullptr && out1_bf16 != nullptr && (single_stream || read_logit1 != nullptr));
    const bool do_read2      = (norm_w2 != nullptr && out2_bf16 != nullptr && (single_stream || read_logit2 != nullptr));
    const bool do_lat_norm   = HAS_LATENT && (latent_norm_w != nullptr && latent_out_bf16 != nullptr);
    uint4 si_reg[3], nw1_reg = make_uint4(0, 0, 0, 0), nw2_reg = make_uint4(0, 0, 0, 0);

    float v_main[8], v_lat[12], lnw_reg[12];
    [[maybe_unused]] uint4 raw_bf16 = make_uint4(0u, 0u, 0u, 0u);
    if (!HAS_LATENT || tid < 384) {
        if constexpr (BF16_HOP0) {
            raw_bf16 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + int64_t(bid) * 3072LL)[tid];
            glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + ring_base) + tid, raw_bf16);
        } else {
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(bid) * 3072LL, tid, v_main);
            store_f32_8_uc(p1_b0, ring_base, tid, v_main);
        }
    } else if constexpr (HAS_LATENT) {
        load_latent_12_f32(latent_partial_f32, int64_t(bid) * 768LL, tid - 384, v_lat);
        store_f32_12_uc(p1_b0, ring_base + 3072LL, tid - 384, v_lat);
    }

    wave_drain_vmcnt();
    __syncthreads();
    if constexpr (TP_SIZE == 2) {
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data0 + fslot], seq, hs);
        if constexpr (BF16_HOP0) {
            if (!HAS_LATENT || tid < 384) unpack_u4_bf16_to_f32(raw_bf16, v_main);
        }
        prefetch_wide_epilogue_3072<HAS_LATENT>(bid, tid, single_stream, streams_in, do_read1, norm_w1, do_read2, norm_w2, do_lat_norm, latent_norm_w, si_reg, nw1_reg, nw2_reg, lnw_reg);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fslot], seq, hs);
    } else {
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data0 + fslot], seq, hs);
        if constexpr (BF16_HOP0) {
            if (!HAS_LATENT || tid < 384) unpack_u4_bf16_to_f32(raw_bf16, v_main);
        }
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fslot], seq, hs);
    }
    __syncthreads();
    {
        const bool lt1 = (lt_mask & 1u) != 0u;
        if (!HAS_LATENT || tid < 384) {
            float pv[8];
            if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + ring_base) + tid), pv);
            else                     load_f32_8_glc(local_b0, ring_base, tid, pv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v_main[i] = det_add(v_main[i], pv[i], lt1);
        } else if constexpr (HAS_LATENT) {
            float pl[12]; load_f32_12_glc(local_b0, ring_base + 3072LL, tid - 384, pl);
            #pragma unroll
            for (int i = 0; i < 12; ++i) v_lat[i] = det_add(v_lat[i], pl[i], lt1);
        }
    }

    if constexpr (TP_SIZE >= 4) {
        if (!HAS_LATENT || tid < 384) store_f32_8_uc(p2_b1, ring_base, tid, v_main);
        else if constexpr (HAS_LATENT) store_f32_12_uc(p2_b1, ring_base + 3072LL, tid - 384, v_lat);
        wave_drain_vmcnt();
        __syncthreads();
        if constexpr (TP_SIZE == 4) {
            if (tid == 0) xgmi_signal_uc64(&p2_flags[kU64Data1 + fslot], seq, hs);
            prefetch_wide_epilogue_3072<HAS_LATENT>(bid, tid, single_stream, streams_in, do_read1, norm_w1, do_read2, norm_w2, do_lat_norm, latent_norm_w, si_reg, nw1_reg, nw2_reg, lnw_reg);
            if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data1 + fslot], seq, hs);
        } else {
            if (tid == 0) { xgmi_signal_uc64(&p2_flags[kU64Data1 + fslot], seq, hs); xgmi_wait_ge_uc64(&local_flags[kU64Data1 + fslot], seq, hs); }
        }
        __syncthreads();
        const bool lt2 = (lt_mask & 2u) != 0u;
        if (!HAS_LATENT || tid < 384) {
            float pv[8]; load_f32_8_glc(local_b1, ring_base, tid, pv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v_main[i] = det_add(v_main[i], pv[i], lt2);
        } else if constexpr (HAS_LATENT) {
            float pl[12]; load_f32_12_glc(local_b1, ring_base + 3072LL, tid - 384, pl);
            #pragma unroll
            for (int i = 0; i < 12; ++i) v_lat[i] = det_add(v_lat[i], pl[i], lt2);
        }
    }

    if constexpr (TP_SIZE >= 8) {
        if (!HAS_LATENT || tid < 384) store_f32_8_uc(p3_b2, ring_base, tid, v_main);
        else if constexpr (HAS_LATENT) store_f32_12_uc(p3_b2, ring_base + 3072LL, tid - 384, v_lat);
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) xgmi_signal_uc64(&p3_flags[kU64Data2 + fslot], seq, hs);
        prefetch_wide_epilogue_3072<HAS_LATENT>(bid, tid, single_stream, streams_in, do_read1, norm_w1, do_read2, norm_w2, do_lat_norm, latent_norm_w, si_reg, nw1_reg, nw2_reg, lnw_reg);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data2 + fslot], seq, hs);
        __syncthreads();
        const bool lt3 = (lt_mask & 4u) != 0u;
        if (!HAS_LATENT || tid < 384) {
            float pv[8]; load_f32_8_glc(local_b2, ring_base, tid, pv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v_main[i] = det_add(v_main[i], pv[i], lt3);
        } else if constexpr (HAS_LATENT) {
            float pl[12]; load_f32_12_glc(local_b2, ring_base + 3072LL, tid - 384, pl);
            #pragma unroll
            for (int i = 0; i < 12; ++i) v_lat[i] = det_add(v_lat[i], pl[i], lt3);
        }
    }

    if constexpr (SINGLE_TOK) {
        if (tid == 0) {
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    fused_wide_epilogue_3072<HAS_LATENT>(
        v_main, v_lat, bid, tid, single_stream, (extra_before_ar == 0 && extra_bf16 != nullptr), extra_bf16,
        si_reg, nw1_reg, nw2_reg, lnw_reg, write_logit, retention_logit, streams_out,
        do_read1, read_logit1, out1_bf16, do_read2, read_logit2, out2_bf16,
        do_lat_norm, latent_out_bf16, max_forget, eps, s_wave1, s_wave2);

    if constexpr (!SINGLE_TOK) {
        __syncthreads();
        if (tid == 0) {
            uint32_t done = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64LocalDone), 1u,
                                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (done == static_cast<uint32_t>(gridDim.x)) {
                __hip_atomic_store(u32_ptr(local_flags, kU64LocalDone), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// 1-Shot Direct All-to-All FullMesh Wide AR (1 RTT for MI300X/MI325X/MI355X FULL_MESH4/8, 0-ULP bit-exact!)
template <int TP_SIZE, bool SINGLE_TOK, bool HAS_LATENT, bool BF16_HOP0>
__global__ __launch_bounds__(HAS_LATENT ? 448 : 384)
void xgmi_ar_wide_decode_fullmesh_3072_kernel(
    PeerPtrTable8 tbl, int32_t my_rank,
    uint64_t* __restrict__ seq_counter_dev, int64_t ring_dim,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const float* __restrict__ latent_partial_f32, const uint16_t* __restrict__ latent_norm_w,
    uint16_t* __restrict__ latent_out_bf16,
    const uint4* __restrict__ streams_in,
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ retention_logit,
    uint4* __restrict__ streams_out,
    const uint16_t* __restrict__ read_logit1, const uint4* __restrict__ norm_w1, uint4* __restrict__ out1_bf16,
    const uint16_t* __restrict__ read_logit2, const uint4* __restrict__ norm_w2, uint4* __restrict__ out2_bf16,
    float max_forget, float eps
) {
    __shared__ float s_wave1[6], s_wave2[6];
    const int bid = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int tid = int(threadIdx.x);
    uint64_t* local_flags = select_peer8(tbl.flags, my_rank);
    float*    local_b0    = static_cast<float*>(select_peer8(tbl.b0, my_rank));
    const uint64_t seq =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    const int64_t slot_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid * TP_SIZE) * ring_dim;
    const int64_t dst_off   = slot_base + int64_t(my_rank) * ring_dim;

    const bool single_stream = (write_logit == nullptr && retention_logit == nullptr);
    const bool do_read1      = (norm_w1 != nullptr && out1_bf16 != nullptr && (single_stream || read_logit1 != nullptr));
    const bool do_read2      = (norm_w2 != nullptr && out2_bf16 != nullptr && (single_stream || read_logit2 != nullptr));
    const bool do_lat_norm   = HAS_LATENT && (latent_norm_w != nullptr && latent_out_bf16 != nullptr);
    uint4 si_reg[3], nw1_reg = make_uint4(0u, 0u, 0u, 0u), nw2_reg = make_uint4(0u, 0u, 0u, 0u);

    float v_main[8], v_lat[12], lnw_reg[12];
    [[maybe_unused]] uint4 raw_bf16 = make_uint4(0u, 0u, 0u, 0u);
    if (!HAS_LATENT || tid < 384) {
        if constexpr (BF16_HOP0) {
            raw_bf16 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + int64_t(bid) * 3072LL)[tid];
        } else {
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(bid) * 3072LL, tid, v_main);
        }
        #pragma unroll
        for (int d = 0; d < TP_SIZE; ++d) {
            if (d != my_rank) {
                float* dst_b0 = static_cast<float*>(select_peer8(tbl.b0, d));
                if constexpr (BF16_HOP0) glc_slc_store_u4(reinterpret_cast<uint4*>(dst_b0 + dst_off) + tid, raw_bf16);
                else                     store_f32_8_uc(dst_b0, dst_off, tid, v_main);
            }
        }
    } else if constexpr (HAS_LATENT) {
        load_latent_12_f32(latent_partial_f32, int64_t(bid) * 768LL, tid - 384, v_lat);
        #pragma unroll
        for (int d = 0; d < TP_SIZE; ++d) {
            if (d != my_rank) {
                float* dst_b0 = static_cast<float*>(select_peer8(tbl.b0, d));
                store_f32_12_uc(dst_b0, dst_off + 3072LL, tid - 384, v_lat);
            }
        }
    }

    wave_drain_vmcnt();
    __syncthreads();
    if (tid < TP_SIZE && tid != my_rank) {
        uint64_t* dst_fl = select_peer8(tbl.flags, tid);
        xgmi_signal_uc64(&dst_fl[kU64Data0 + fullmesh_flag_slot<TP_SIZE, SINGLE_TOK>(bid, my_rank)], seq);
    }
    if constexpr (BF16_HOP0) {
        if (!HAS_LATENT || tid < 384) unpack_u4_bf16_to_f32(raw_bf16, v_main);
    }
    prefetch_wide_epilogue_3072<HAS_LATENT>(
        bid, tid, single_stream, streams_in, do_read1, norm_w1, do_read2, norm_w2,
        do_lat_norm, latent_norm_w, si_reg, nw1_reg, nw2_reg, lnw_reg);
    if (tid < TP_SIZE && tid != my_rank) {
        xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fullmesh_flag_slot<TP_SIZE, SINGLE_TOK>(bid, tid)], seq);
    }
    __syncthreads();

    // Low-VGPR exact binary-tree reduction in canonical rank order (0+1)+(2+3) [+ ((4+5)+(6+7))] -> 0 spills!
    if (!HAS_LATENT || tid < 384) {
        auto load_rk = [&](int rk, float out[8]) {
            if (rk == my_rank) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) out[i] = v_main[i];
            } else {
                const int64_t roff = slot_base + int64_t(rk) * ring_dim;
                if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + roff) + tid), out);
                else                     load_f32_8_glc(local_b0, roff, tid, out);
            }
        };
        float a[8], b[8], acc0[8];
        load_rk(0, a); load_rk(1, b);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc0[i] = a[i] + b[i];
        load_rk(2, a); load_rk(3, b);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc0[i] = acc0[i] + (a[i] + b[i]);
        if constexpr (TP_SIZE == 8) {
            float acc1[8];
            load_rk(4, a); load_rk(5, b);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc1[i] = a[i] + b[i];
            load_rk(6, a); load_rk(7, b);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc0[i] = acc0[i] + (acc1[i] + (a[i] + b[i]));
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) v_main[i] = acc0[i];
    } else if constexpr (HAS_LATENT) {
        const int lane = tid - 384;
        auto load_lrk = [&](int rk, float out[12]) {
            if (rk == my_rank) {
                #pragma unroll
                for (int i = 0; i < 12; ++i) out[i] = v_lat[i];
            } else {
                const int64_t roff = slot_base + int64_t(rk) * ring_dim + 3072LL;
                load_f32_12_glc(local_b0, roff, lane, out);
            }
        };
        float a[12], b[12], acc0[12];
        load_lrk(0, a); load_lrk(1, b);
        #pragma unroll
        for (int i = 0; i < 12; ++i) acc0[i] = a[i] + b[i];
        load_lrk(2, a); load_lrk(3, b);
        #pragma unroll
        for (int i = 0; i < 12; ++i) acc0[i] = acc0[i] + (a[i] + b[i]);
        if constexpr (TP_SIZE == 8) {
            float acc1[12];
            load_lrk(4, a); load_lrk(5, b);
            #pragma unroll
            for (int i = 0; i < 12; ++i) acc1[i] = a[i] + b[i];
            load_lrk(6, a); load_lrk(7, b);
            #pragma unroll
            for (int i = 0; i < 12; ++i) acc0[i] = acc0[i] + (acc1[i] + (a[i] + b[i]));
        }
        #pragma unroll
        for (int i = 0; i < 12; ++i) v_lat[i] = acc0[i];
    }

    if constexpr (SINGLE_TOK) {
        if (tid == 0) {
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    fused_wide_epilogue_3072<HAS_LATENT>(
        v_main, v_lat, bid, tid, single_stream, (extra_before_ar == 0 && extra_bf16 != nullptr), extra_bf16,
        si_reg, nw1_reg, nw2_reg, lnw_reg, write_logit, retention_logit, streams_out,
        do_read1, read_logit1, out1_bf16, do_read2, read_logit2, out2_bf16,
        do_lat_norm, latent_out_bf16, max_forget, eps, s_wave1, s_wave2);

    if constexpr (!SINGLE_TOK) {
        __syncthreads();
        if (tid == 0) {
            uint32_t done = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64LocalDone), 1u,
                                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (done == static_cast<uint32_t>(gridDim.x)) {
                __hip_atomic_store(u32_ptr(local_flags, kU64LocalDone), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// 1-CTA/token TP=4 Direct-Link Tree Wide AR (T <= 64, lossless BF16_HOP0 for ALL T>=1, Hub signals Leaf BEFORE epilogue!)
template <bool SINGLE_TOK, bool HAS_LATENT, bool IS_HUB, bool BF16_HOP0>
__global__ __launch_bounds__(HAS_LATENT ? 448 : 384)
void xgmi_ar_wide_decode_tree4_3072_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p1_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags, uint64_t* __restrict__ p2_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask, int64_t ring_dim,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const float* __restrict__ latent_partial_f32, const uint16_t* __restrict__ latent_norm_w,
    uint16_t* __restrict__ latent_out_bf16,
    const uint4* __restrict__ streams_in,
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ retention_logit,
    uint4* __restrict__ streams_out,
    const uint16_t* __restrict__ read_logit1, const uint4* __restrict__ norm_w1, uint4* __restrict__ out1_bf16,
    const uint16_t* __restrict__ read_logit2, const uint4* __restrict__ norm_w2, uint4* __restrict__ out2_bf16,
    float max_forget, float eps
) {
    __shared__ float s_wave1[6], s_wave2[6];
    const int bid   = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int fslot = SINGLE_TOK ? 0 : cta_flag_slot(bid);
    const int tid   = int(threadIdx.x);
    const uint64_t seq =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    const int64_t ring_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid) * ring_dim;

    const bool single_stream = (write_logit == nullptr && retention_logit == nullptr);
    const bool do_read1      = (norm_w1 != nullptr && out1_bf16 != nullptr && (single_stream || read_logit1 != nullptr));
    const bool do_read2      = (norm_w2 != nullptr && out2_bf16 != nullptr && (single_stream || read_logit2 != nullptr));
    const bool do_lat_norm   = HAS_LATENT && (latent_norm_w != nullptr && latent_out_bf16 != nullptr);
    uint4 si_reg[3], nw1_reg = make_uint4(0, 0, 0, 0), nw2_reg = make_uint4(0, 0, 0, 0);

    float v_main[8], v_lat[12], lnw_reg[12];
    [[maybe_unused]] uint4 raw_bf16 = make_uint4(0u, 0u, 0u, 0u);
    if (!HAS_LATENT || tid < 384) {
        if constexpr (BF16_HOP0 && !IS_HUB) {
            raw_bf16 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + int64_t(bid) * 3072LL)[tid];
        } else {
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(bid) * 3072LL, tid, v_main);
        }
    } else if constexpr (HAS_LATENT) {
        load_latent_12_f32(latent_partial_f32, int64_t(bid) * 768LL, tid - 384, v_lat);
    }

    if constexpr (!IS_HUB) {
        if (!HAS_LATENT || tid < 384) {
            if constexpr (BF16_HOP0) glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + ring_base) + tid, raw_bf16);
            else store_f32_8_uc(p1_b0, ring_base, tid, v_main);
        } else if constexpr (HAS_LATENT) {
            store_f32_12_uc(p1_b0, ring_base + 3072LL, tid - 384, v_lat);
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data0 + fslot], seq);
        prefetch_wide_epilogue_3072<HAS_LATENT>(bid, tid, single_stream, streams_in, do_read1, norm_w1, do_read2, norm_w2, do_lat_norm, latent_norm_w, si_reg, nw1_reg, nw2_reg, lnw_reg);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data2 + fslot], seq);
        __syncthreads();
        if (!HAS_LATENT || tid < 384) load_f32_8_glc(local_b2, ring_base, tid, v_main);
        else if constexpr (HAS_LATENT) load_f32_12_glc(local_b2, ring_base + 3072LL, tid - 384, v_lat);
    } else {
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fslot], seq);
        __syncthreads();
        {
            const bool lt1 = (lt_mask & 1u) != 0u;
            if (!HAS_LATENT || tid < 384) {
                float pv[8];
                if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + ring_base) + tid), pv);
                else load_f32_8_glc(local_b0, ring_base, tid, pv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v_main[i] = det_add(v_main[i], pv[i], lt1);
                store_f32_8_uc(p2_b1, ring_base, tid, v_main);
            } else if constexpr (HAS_LATENT) {
                float pl[12]; load_f32_12_glc(local_b0, ring_base + 3072LL, tid - 384, pl);
                #pragma unroll
                for (int i = 0; i < 12; ++i) v_lat[i] = det_add(v_lat[i], pl[i], lt1);
                store_f32_12_uc(p2_b1, ring_base + 3072LL, tid - 384, v_lat);
            }
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) xgmi_signal_uc64(&p2_flags[kU64Data1 + fslot], seq);
        prefetch_wide_epilogue_3072<HAS_LATENT>(bid, tid, single_stream, streams_in, do_read1, norm_w1, do_read2, norm_w2, do_lat_norm, latent_norm_w, si_reg, nw1_reg, nw2_reg, lnw_reg);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data1 + fslot], seq);
        __syncthreads();
        {
            const bool lt2 = (lt_mask & 2u) != 0u;
            if (!HAS_LATENT || tid < 384) {
                float pv[8]; load_f32_8_glc(local_b1, ring_base, tid, pv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v_main[i] = det_add(v_main[i], pv[i], lt2);
                store_f32_8_uc(p1_b2, ring_base, tid, v_main);
            } else if constexpr (HAS_LATENT) {
                float pl[12]; load_f32_12_glc(local_b1, ring_base + 3072LL, tid - 384, pl);
                #pragma unroll
                for (int i = 0; i < 12; ++i) v_lat[i] = det_add(v_lat[i], pl[i], lt2);
                store_f32_12_uc(p1_b2, ring_base + 3072LL, tid - 384, v_lat);
            }
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data2 + fslot], seq);
    }

    if constexpr (SINGLE_TOK) {
        if (tid == 0) {
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    fused_wide_epilogue_3072<HAS_LATENT>(
        v_main, v_lat, bid, tid, single_stream, (extra_before_ar == 0 && extra_bf16 != nullptr), extra_bf16,
        si_reg, nw1_reg, nw2_reg, lnw_reg, write_logit, retention_logit, streams_out,
        do_read1, read_logit1, out1_bf16, do_read2, read_logit2, out2_bf16,
        do_lat_norm, latent_out_bf16, max_forget, eps, s_wave1, s_wave2);

    if constexpr (!SINGLE_TOK) {
        __syncthreads();
        if (tid == 0) {
            uint32_t done = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64LocalDone), 1u,
                                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (done == static_cast<uint32_t>(gridDim.x)) {
                __hip_atomic_store(u32_ptr(local_flags, kU64LocalDone), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// Prefill Wide AR (chunked 16B uint4/float4 pipeline, BF16_HOP0 + hoisted norm weights + host_staged safe!)
template <int TP_SIZE, bool HAS_LATENT, bool BF16_HOP0>
__global__ __launch_bounds__(HAS_LATENT ? 448 : 384)
void xgmi_ar_wide_prefill_3072_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const float* __restrict__ latent_partial_f32, const uint16_t* __restrict__ latent_norm_w,
    uint16_t* __restrict__ latent_out_bf16,
    const uint4* __restrict__ streams_in,
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ retention_logit,
    uint4* __restrict__ streams_out,
    const uint16_t* __restrict__ read_logit1, const uint4* __restrict__ norm_w1, uint4* __restrict__ out1_bf16,
    const uint16_t* __restrict__ read_logit2, const uint4* __restrict__ norm_w2, uint4* __restrict__ out2_bf16,
    int32_t tok_off, int32_t chunk_toks, float max_forget, float eps
) {
    __shared__ float s_wave1[6], s_wave2[6];
    const int bid = int(blockIdx.x), tid = int(threadIdx.x), nctas = int(gridDim.x);
    const bool hs = (lt_mask & kLtHostStaged) != 0u;
    const uint64_t seq =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    const int64_t stride_f = HAS_LATENT ? 3840LL : 3072LL;
    const int t_lo = int((int64_t(bid) * chunk_toks) / nctas);
    const int t_hi = int((int64_t(bid + 1) * chunk_toks) / nctas);

    const bool lt1 = (lt_mask & 1u) != 0u;
    const bool lt2 = (lt_mask & 2u) != 0u;
    const bool lt3 = (lt_mask & 4u) != 0u;
    const bool single_stream = (write_logit == nullptr && retention_logit == nullptr);
    const bool do_read1      = (norm_w1 != nullptr && out1_bf16 != nullptr && (single_stream || read_logit1 != nullptr));
    const bool do_read2      = (norm_w2 != nullptr && out2_bf16 != nullptr && (single_stream || read_logit2 != nullptr));
    const bool do_lat_norm   = HAS_LATENT && (latent_norm_w != nullptr && latent_out_bf16 != nullptr);

    // Hoist norm weights once per CTA instead of reloading on every token!
    uint4 nw1_reg = make_uint4(0u, 0u, 0u, 0u), nw2_reg = make_uint4(0u, 0u, 0u, 0u);
    float lnw_reg[12];
    if (!HAS_LATENT || tid < 384) {
        if (do_read1) nw1_reg = norm_w1[tid];
        if (do_read2) nw2_reg = norm_w2[tid];
    } else if constexpr (HAS_LATENT) {
        if (do_lat_norm) load_bf16_12(latent_norm_w, tid - 384, lnw_reg);
    }

    xgmi_pf_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq, static_cast<uint32_t>(nctas), hs);

    // Hop 0 -> p1_b0 (16B uint4 BF16_HOP0 cuts Hop-0 bytes 2x!)
    for (int lt = t_lo; lt < t_hi; ++lt) {
        const int t = tok_off + lt;
        const int64_t buf_base = int64_t(lt) * stride_f;
        if (!HAS_LATENT || tid < 384) {
            if constexpr (BF16_HOP0) {
                const uint4 raw = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + int64_t(t) * 3072LL)[tid];
                glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + buf_base) + tid, raw);
            } else {
                float v[8]; load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * 3072LL, tid, v);
                store_f32_8_uc(p1_b0, buf_base, tid, v);
            }
        } else if constexpr (HAS_LATENT) {
            float l[12]; load_latent_12_f32(latent_partial_f32, int64_t(t) * 768LL, tid - 384, l);
            store_f32_12_uc(p1_b0, buf_base + 3072LL, tid - 384, l);
        }
    }
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, seq, 1ULL, static_cast<uint32_t>(nctas), hs);

    if constexpr (TP_SIZE >= 4) {
        for (int lt = t_lo; lt < t_hi; ++lt) {
            const int t = tok_off + lt;
            const int64_t buf_base = int64_t(lt) * stride_f;
            if (!HAS_LATENT || tid < 384) {
                float v[8], p[8];
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * 3072LL, tid, v);
                if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + buf_base) + tid), p);
                else                     load_f32_8_glc(local_b0, buf_base, tid, p);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt1);
                store_f32_8_uc(p2_b1, buf_base, tid, v);
                store_f32_8_uc(local_b0, buf_base, tid, v);
            } else if constexpr (HAS_LATENT) {
                float l[12], p[12];
                load_latent_12_f32(latent_partial_f32, int64_t(t) * 768LL, tid - 384, l);
                load_f32_12_glc(local_b0, buf_base + 3072LL, tid - 384, p);
                #pragma unroll
                for (int i = 0; i < 12; ++i) l[i] = det_add(l[i], p[i], lt1);
                store_f32_12_uc(p2_b1, buf_base + 3072LL, tid - 384, l);
                store_f32_12_uc(local_b0, buf_base + 3072LL, tid - 384, l);
            }
        }
        xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, seq, 2ULL, static_cast<uint32_t>(nctas), hs);
    }

    if constexpr (TP_SIZE >= 8) {
        for (int lt = t_lo; lt < t_hi; ++lt) {
            const int64_t buf_base = int64_t(lt) * stride_f;
            if (!HAS_LATENT || tid < 384) {
                float v[8], p[8];
                load_f32_8_glc(local_b0, buf_base, tid, v);
                load_f32_8_glc(local_b1, buf_base, tid, p);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt2);
                store_f32_8_uc(p3_b2, buf_base, tid, v);
                store_f32_8_uc(local_b1, buf_base, tid, v);
            } else if constexpr (HAS_LATENT) {
                float l[12], p[12];
                load_f32_12_glc(local_b0, buf_base + 3072LL, tid - 384, l);
                load_f32_12_glc(local_b1, buf_base + 3072LL, tid - 384, p);
                #pragma unroll
                for (int i = 0; i < 12; ++i) l[i] = det_add(l[i], p[i], lt2);
                store_f32_12_uc(p3_b2, buf_base + 3072LL, tid - 384, l);
                store_f32_12_uc(local_b1, buf_base + 3072LL, tid - 384, l);
            }
        }
        xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, seq, 3ULL, static_cast<uint32_t>(nctas), hs);
    }

    for (int lt = t_lo; lt < t_hi; ++lt) {
        const int t = tok_off + lt;
        const int64_t buf_base = int64_t(lt) * stride_f;
        float v_main[8], v_lat[12];
        uint4 si_reg[3];
        if (!HAS_LATENT || tid < 384) {
            float p[8];
            if constexpr (TP_SIZE == 2) {
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * 3072LL, tid, v_main);
                if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + buf_base) + tid), p);
                else                     load_f32_8_glc(local_b0, buf_base, tid, p);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v_main[i] = det_add(v_main[i], p[i], lt1);
            } else if constexpr (TP_SIZE == 4) {
                load_f32_8_glc(local_b0, buf_base, tid, v_main);
                load_f32_8_glc(local_b1, buf_base, tid, p);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v_main[i] = det_add(v_main[i], p[i], lt2);
            } else {
                load_f32_8_glc(local_b1, buf_base, tid, v_main);
                load_f32_8_glc(local_b2, buf_base, tid, p);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v_main[i] = det_add(v_main[i], p[i], lt3);
            }
            if (single_stream) {
                si_reg[0] = streams_in[int64_t(t) * 384LL + tid];
            } else {
                const uint4* sb = streams_in + int64_t(t) * (3LL * 384LL);
                si_reg[0] = sb[0 * 384 + tid];
                si_reg[1] = sb[1 * 384 + tid];
                si_reg[2] = sb[2 * 384 + tid];
            }
        } else if constexpr (HAS_LATENT) {
            float p[12];
            if constexpr (TP_SIZE == 2) {
                load_latent_12_f32(latent_partial_f32, int64_t(t) * 768LL, tid - 384, v_lat);
                load_f32_12_glc(local_b0, buf_base + 3072LL, tid - 384, p);
                #pragma unroll
                for (int i = 0; i < 12; ++i) v_lat[i] = det_add(v_lat[i], p[i], lt1);
            } else if constexpr (TP_SIZE == 4) {
                load_f32_12_glc(local_b0, buf_base + 3072LL, tid - 384, v_lat);
                load_f32_12_glc(local_b1, buf_base + 3072LL, tid - 384, p);
                #pragma unroll
                for (int i = 0; i < 12; ++i) v_lat[i] = det_add(v_lat[i], p[i], lt2);
            } else {
                load_f32_12_glc(local_b1, buf_base + 3072LL, tid - 384, v_lat);
                load_f32_12_glc(local_b2, buf_base + 3072LL, tid - 384, p);
                #pragma unroll
                for (int i = 0; i < 12; ++i) v_lat[i] = det_add(v_lat[i], p[i], lt3);
            }
        }
        fused_wide_epilogue_3072<HAS_LATENT>(
            v_main, v_lat, t, tid, single_stream, (extra_before_ar == 0 && extra_bf16 != nullptr), extra_bf16,
            si_reg, nw1_reg, nw2_reg, lnw_reg, write_logit, retention_logit, streams_out,
            do_read1, read_logit1, out1_bf16, do_read2, read_logit2, out2_bf16,
            do_lat_norm, latent_out_bf16, max_forget, eps, s_wave1, s_wave2);
        if (do_read1 || do_read2) __syncthreads();
    }

    xgmi_pf_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq, static_cast<uint32_t>(nctas), hs);
}

// Token-Partitioned FP32-Exact Hypercube RS+AG Prefill Wide AR for TP=4 (2.0x less inter-OAM bytes, 0-ULP FP32 exact!)
// Disjoint b2 regions (4*Q <= max_toks_buf): [0..Q-1] AG1 from P2, [Q..3Q-1] AG0 from P1, [3Q..4Q-1] own quad!
template <bool HAS_LATENT, bool BF16_HOP0>
__global__ __launch_bounds__(HAS_LATENT ? 448 : 384)
void xgmi_ar_wide_prefill_rsag_tp4_3072_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,
    float* __restrict__ p2_b2,    float* __restrict__ p1_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags, uint64_t* __restrict__ p2_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask, int32_t cube_coord,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const float* __restrict__ latent_partial_f32, const uint16_t* __restrict__ latent_norm_w,
    uint16_t* __restrict__ latent_out_bf16,
    const uint4* __restrict__ streams_in,
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ retention_logit,
    uint4* __restrict__ streams_out,
    const uint16_t* __restrict__ read_logit1, const uint4* __restrict__ norm_w1, uint4* __restrict__ out1_bf16,
    const uint16_t* __restrict__ read_logit2, const uint4* __restrict__ norm_w2, uint4* __restrict__ out2_bf16,
    int32_t tok_off, int32_t chunk_toks, float max_forget, float eps
) {
    __shared__ float s_wave1[6], s_wave2[6];
    const int bid = int(blockIdx.x), tid = int(threadIdx.x), nctas = int(gridDim.x);
    const bool hs = (lt_mask & kLtHostStaged) != 0u;
    const uint64_t s_rs =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    const uint64_t s_ag = s_rs + 1ULL;

    const int64_t stride_f = HAS_LATENT ? 3840LL : 3072LL;
    const int Q  = chunk_toks >> 2;
    const int c0 = cube_coord & 1;
    const int c1 = (cube_coord >> 1) & 1;
    const bool lt1 = (lt_mask & 1u) != 0u;
    const bool lt2 = (lt_mask & 2u) != 0u;

    const bool single_stream = (write_logit == nullptr && retention_logit == nullptr);
    const bool do_read1      = (norm_w1 != nullptr && out1_bf16 != nullptr && (single_stream || read_logit1 != nullptr));
    const bool do_read2      = (norm_w2 != nullptr && out2_bf16 != nullptr && (single_stream || read_logit2 != nullptr));
    const bool do_lat_norm   = HAS_LATENT && (latent_norm_w != nullptr && latent_out_bf16 != nullptr);

    uint4 nw1_reg = make_uint4(0u, 0u, 0u, 0u), nw2_reg = make_uint4(0u, 0u, 0u, 0u);
    float lnw_reg[12];
    if (!HAS_LATENT || tid < 384) {
        if (do_read1) nw1_reg = norm_w1[tid];
        if (do_read2) nw2_reg = norm_w2[tid];
    } else if constexpr (HAS_LATENT) {
        if (do_lat_norm) load_bf16_12(latent_norm_w, tid - 384, lnw_reg);
    }

    xgmi_pf_entry_barrier<4>(local_flags, p1_flags, p2_flags, local_flags, s_rs, static_cast<uint32_t>(nctas), hs);

    const int h_lo = int((int64_t(bid) * (2 * Q)) / nctas);
    const int h_hi = int((int64_t(bid + 1) * (2 * Q)) / nctas);
    const int q_lo = int((int64_t(bid) * Q) / nctas);
    const int q_hi = int((int64_t(bid + 1) * Q) / nctas);
    const int t_lo = int((int64_t(bid) * chunk_toks) / nctas);
    const int t_hi = int((int64_t(bid + 1) * chunk_toks) / nctas);

    // RS0 (P1): send Half(1 - c0) [2Q tokens] -> p1_b0[0..2Q-1]
    const int other_h_tok = tok_off + (1 - c0) * (2 * Q);
    for (int i = h_lo; i < h_hi; ++i) {
        const int t = other_h_tok + i;
        const int64_t bo = int64_t(i) * stride_f;
        if (!HAS_LATENT || tid < 384) {
            if constexpr (BF16_HOP0) {
                const uint4 raw = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + int64_t(t) * 3072LL)[tid];
                glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + bo) + tid, raw);
            } else {
                float v[8]; load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * 3072LL, tid, v);
                store_f32_8_uc(p1_b0, bo, tid, v);
            }
        } else if constexpr (HAS_LATENT) {
            float l[12]; load_latent_12_f32(latent_partial_f32, int64_t(t) * 768LL, tid - 384, l);
            store_f32_12_uc(p1_b0, bo + 3072LL, tid - 384, l);
        }
    }
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, s_rs, 1ULL, static_cast<uint32_t>(nctas), hs);

    // RS1 (P2): reduce Quad(c0, 1 - c1) [Q tokens] -> send FP32 to p2_b1[0..Q-1]
    const int p2_q_tok = tok_off + (c0 * 2 + (1 - c1)) * Q;
    for (int q = q_lo; q < q_hi; ++q) {
        const int t = p2_q_tok + q;
        const int64_t b0_off = int64_t((1 - c1) * Q + q) * stride_f;
        const int64_t b1_off = int64_t(q) * stride_f;
        if (!HAS_LATENT || tid < 384) {
            float mv[8], pv[8];
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * 3072LL, tid, mv);
            if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + b0_off) + tid), pv);
            else                     load_f32_8_glc(local_b0, b0_off, tid, pv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) mv[i] = det_add(mv[i], pv[i], lt1);
            store_f32_8_uc(p2_b1, b1_off, tid, mv);
        } else if constexpr (HAS_LATENT) {
            float ml[12], pl[12];
            load_latent_12_f32(latent_partial_f32, int64_t(t) * 768LL, tid - 384, ml);
            load_f32_12_glc(local_b0, b0_off + 3072LL, tid - 384, pl);
            #pragma unroll
            for (int i = 0; i < 12; ++i) ml[i] = det_add(ml[i], pl[i], lt1);
            store_f32_12_uc(p2_b1, b1_off + 3072LL, tid - 384, ml);
        }
    }
    xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, s_rs, 2ULL, static_cast<uint32_t>(nctas), hs);

    // Reduce + AG1 (P2): complete owned Quad(c0, c1) -> write p2_b2[0..Q-1] AND local_b2[3Q..4Q-1]
    const int my_q_tok = tok_off + (c0 * 2 + c1) * Q;
    for (int q = q_lo; q < q_hi; ++q) {
        const int t = my_q_tok + q;
        const int64_t b0_off  = int64_t(c1 * Q + q) * stride_f;
        const int64_t b1_off  = int64_t(q) * stride_f;
        const int64_t own_off = int64_t(3 * Q + q) * stride_f;
        if (!HAS_LATENT || tid < 384) {
            float mv[8], p0[8], p1[8];
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * 3072LL, tid, mv);
            if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + b0_off) + tid), p0);
            else                     load_f32_8_glc(local_b0, b0_off, tid, p0);
            load_f32_8_glc(local_b1, b1_off, tid, p1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) mv[i] = det_add(det_add(mv[i], p0[i], lt1), p1[i], lt2);
            store_f32_8_uc(p2_b2, b1_off, tid, mv);
            store_f32_8_uc(local_b2, own_off, tid, mv);
        } else if constexpr (HAS_LATENT) {
            float ml[12], p0[12], p1[12];
            load_latent_12_f32(latent_partial_f32, int64_t(t) * 768LL, tid - 384, ml);
            load_f32_12_glc(local_b0, b0_off + 3072LL, tid - 384, p0);
            load_f32_12_glc(local_b1, b1_off + 3072LL, tid - 384, p1);
            #pragma unroll
            for (int i = 0; i < 12; ++i) ml[i] = det_add(det_add(ml[i], p0[i], lt1), p1[i], lt2);
            store_f32_12_uc(p2_b2, b1_off + 3072LL, tid - 384, ml);
            store_f32_12_uc(local_b2, own_off + 3072LL, tid - 384, ml);
        }
    }
    xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, s_ag, 1ULL, static_cast<uint32_t>(nctas), hs);

    // AG0 (P1): push Half(c0) in canonical order [c1_idx = 0, 1] -> p1_b2[Q..3Q-1]
    for (int q = q_lo; q < q_hi; ++q) {
        const int64_t own_off  = int64_t(3 * Q + q) * stride_f;
        const int64_t peer_off = int64_t(q) * stride_f;
        const int64_t dst_own  = int64_t(Q + c1 * Q + q) * stride_f;
        const int64_t dst_peer = int64_t(Q + (1 - c1) * Q + q) * stride_f;
        if (!HAS_LATENT || tid < 384) {
            float u0[8], u1[8];
            load_f32_8_glc(local_b2, own_off, tid, u0);
            load_f32_8_glc(local_b2, peer_off, tid, u1);
            store_f32_8_uc(p1_b2, dst_own, tid, u0);
            store_f32_8_uc(p1_b2, dst_peer, tid, u1);
        } else if constexpr (HAS_LATENT) {
            float l0[12], l1[12];
            load_f32_12_glc(local_b2, own_off + 3072LL, tid - 384, l0);
            load_f32_12_glc(local_b2, peer_off + 3072LL, tid - 384, l1);
            store_f32_12_uc(p1_b2, dst_own + 3072LL, tid - 384, l0);
            store_f32_12_uc(p1_b2, dst_peer + 3072LL, tid - 384, l1);
        }
    }
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, s_ag, 2ULL, static_cast<uint32_t>(nctas), hs);

    // Balanced Fused WideRes Epilogue over all 4*Q tokens (perfect 64-CTA balance!)
    const int my_quad = c0 * 2 + c1;
    const int p2_quad = c0 * 2 + (1 - c1);
    for (int lt = t_lo; lt < t_hi; ++lt) {
        const int quad = lt / Q;
        const int q    = lt - quad * Q;
        int src_tok_slot;
        if (quad == my_quad)      src_tok_slot = 3 * Q + q;
        else if (quad == p2_quad) src_tok_slot = q;
        else                      src_tok_slot = Q + (quad & 1) * Q + q;

        const int t = tok_off + lt;
        const int64_t src_off = int64_t(src_tok_slot) * stride_f;
        float v_main[8], v_lat[12];
        uint4 si_reg[3];
        if (!HAS_LATENT || tid < 384) {
            load_f32_8_glc(local_b2, src_off, tid, v_main);
            if (single_stream) {
                si_reg[0] = streams_in[int64_t(t) * 384LL + tid];
            } else {
                const uint4* sb = streams_in + int64_t(t) * (3LL * 384LL);
                si_reg[0] = sb[0 * 384 + tid];
                si_reg[1] = sb[1 * 384 + tid];
                si_reg[2] = sb[2 * 384 + tid];
            }
        } else if constexpr (HAS_LATENT) {
            load_f32_12_glc(local_b2, src_off + 3072LL, tid - 384, v_lat);
        }
        fused_wide_epilogue_3072<HAS_LATENT>(
            v_main, v_lat, t, tid, single_stream, (extra_before_ar == 0 && extra_bf16 != nullptr), extra_bf16,
            si_reg, nw1_reg, nw2_reg, lnw_reg, write_logit, retention_logit, streams_out,
            do_read1, read_logit1, out1_bf16, do_read2, read_logit2, out2_bf16,
            do_lat_norm, latent_out_bf16, max_forget, eps, s_wave1, s_wave2);
        if (do_read1 || do_read2) __syncthreads();
    }

    xgmi_pf_exit_barrier<4>(local_flags, p1_flags, p2_flags, local_flags, seq_counter_dev, s_ag, static_cast<uint32_t>(nctas), hs);
}

// Token-Partitioned FP32-Exact Hypercube / Twisted-Cube RS+AG Prefill Wide AR for TP=8 (2.67x less inter-OAM bytes!)
// Disjoint regions (6*E <= max_toks_buf):
//   b0[0..4E-1]: RS0 from P1; b1[0..2E-1]: RS1 from P2, b1[2E..4E-1]: AG1 from P2, b1[4E..5E-1]: own;
//   b2[0..E-1]: RS2 from P3, b2[E..2E-1]: AG2 from P3, b2[2E..6E-1]: AG0 from P1.
template <bool HAS_LATENT, bool BF16_HOP0>
__global__ __launch_bounds__(HAS_LATENT ? 448 : 384)
void xgmi_ar_wide_prefill_rsag_tp8_3072_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p3_b2,
    float* __restrict__ p1_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask, int32_t cube_coord,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const float* __restrict__ latent_partial_f32, const uint16_t* __restrict__ latent_norm_w,
    uint16_t* __restrict__ latent_out_bf16,
    const uint4* __restrict__ streams_in,
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ retention_logit,
    uint4* __restrict__ streams_out,
    const uint16_t* __restrict__ read_logit1, const uint4* __restrict__ norm_w1, uint4* __restrict__ out1_bf16,
    const uint16_t* __restrict__ read_logit2, const uint4* __restrict__ norm_w2, uint4* __restrict__ out2_bf16,
    int32_t tok_off, int32_t chunk_toks, float max_forget, float eps
) {
    __shared__ float s_wave1[6], s_wave2[6];
    const int bid = int(blockIdx.x), tid = int(threadIdx.x), nctas = int(gridDim.x);
    const bool hs = (lt_mask & kLtHostStaged) != 0u;
    const uint64_t s_rs =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    const uint64_t s_ag = s_rs + 1ULL;

    const int64_t stride_f = HAS_LATENT ? 3840LL : 3072LL;
    const int E  = chunk_toks >> 3;
    const int c0 = cube_coord & 1;
    const int c1 = (cube_coord >> 1) & 1;
    const int c2 = (cube_coord >> 2) & 1;
    const bool lt1 = (lt_mask & 1u) != 0u;
    const bool lt2 = (lt_mask & 2u) != 0u;
    const bool lt3 = (lt_mask & 4u) != 0u;

    const bool single_stream = (write_logit == nullptr && retention_logit == nullptr);
    const bool do_read1      = (norm_w1 != nullptr && out1_bf16 != nullptr && (single_stream || read_logit1 != nullptr));
    const bool do_read2      = (norm_w2 != nullptr && out2_bf16 != nullptr && (single_stream || read_logit2 != nullptr));
    const bool do_lat_norm   = HAS_LATENT && (latent_norm_w != nullptr && latent_out_bf16 != nullptr);

    uint4 nw1_reg = make_uint4(0u, 0u, 0u, 0u), nw2_reg = make_uint4(0u, 0u, 0u, 0u);
    float lnw_reg[12];
    if (!HAS_LATENT || tid < 384) {
        if (do_read1) nw1_reg = norm_w1[tid];
        if (do_read2) nw2_reg = norm_w2[tid];
    } else if constexpr (HAS_LATENT) {
        if (do_lat_norm) load_bf16_12(latent_norm_w, tid - 384, lnw_reg);
    }

    xgmi_pf_entry_barrier<8>(local_flags, p1_flags, p2_flags, p3_flags, s_rs, static_cast<uint32_t>(nctas), hs);

    const int h_lo = int((int64_t(bid) * (4 * E)) / nctas);
    const int h_hi = int((int64_t(bid + 1) * (4 * E)) / nctas);
    const int q_lo = int((int64_t(bid) * (2 * E)) / nctas);
    const int q_hi = int((int64_t(bid + 1) * (2 * E)) / nctas);
    const int e_lo = int((int64_t(bid) * E) / nctas);
    const int e_hi = int((int64_t(bid + 1) * E) / nctas);
    const int t_lo = int((int64_t(bid) * chunk_toks) / nctas);
    const int t_hi = int((int64_t(bid + 1) * chunk_toks) / nctas);

    // RS0 (P1): send Half(1 - c0) [4E tokens] -> p1_b0[0..4E-1]
    const int other_h_tok = tok_off + (1 - c0) * (4 * E);
    for (int i = h_lo; i < h_hi; ++i) {
        const int t = other_h_tok + i;
        const int64_t bo = int64_t(i) * stride_f;
        if (!HAS_LATENT || tid < 384) {
            if constexpr (BF16_HOP0) {
                const uint4 raw = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + int64_t(t) * 3072LL)[tid];
                glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + bo) + tid, raw);
            } else {
                float v[8]; load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * 3072LL, tid, v);
                store_f32_8_uc(p1_b0, bo, tid, v);
            }
        } else if constexpr (HAS_LATENT) {
            float l[12]; load_latent_12_f32(latent_partial_f32, int64_t(t) * 768LL, tid - 384, l);
            store_f32_12_uc(p1_b0, bo + 3072LL, tid - 384, l);
        }
    }
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, s_rs, 1ULL, static_cast<uint32_t>(nctas), hs);

    // RS1 (P2): reduce Quad(c0, 1 - c1) [2E tokens] -> p2_b1[0..2E-1]
    const int p2_q_tok = tok_off + (c0 * 4 + (1 - c1) * 2) * E;
    for (int q = q_lo; q < q_hi; ++q) {
        const int t = p2_q_tok + q;
        const int64_t b0_off = int64_t((1 - c1) * (2 * E) + q) * stride_f;
        const int64_t b1_off = int64_t(q) * stride_f;
        if (!HAS_LATENT || tid < 384) {
            float mv[8], p0[8];
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * 3072LL, tid, mv);
            if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + b0_off) + tid), p0);
            else                     load_f32_8_glc(local_b0, b0_off, tid, p0);
            #pragma unroll
            for (int i = 0; i < 8; ++i) mv[i] = det_add(mv[i], p0[i], lt1);
            store_f32_8_uc(p2_b1, b1_off, tid, mv);
        } else if constexpr (HAS_LATENT) {
            float ml[12], p0[12];
            load_latent_12_f32(latent_partial_f32, int64_t(t) * 768LL, tid - 384, ml);
            load_f32_12_glc(local_b0, b0_off + 3072LL, tid - 384, p0);
            #pragma unroll
            for (int i = 0; i < 12; ++i) ml[i] = det_add(ml[i], p0[i], lt1);
            store_f32_12_uc(p2_b1, b1_off + 3072LL, tid - 384, ml);
        }
    }
    xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, s_rs, 2ULL, static_cast<uint32_t>(nctas), hs);

    // RS2 (P3): reduce Eighth(c0, c1, 1 - c2) [E tokens] -> p3_b2[0..E-1]
    const int p3_e_tok = tok_off + (c0 * 4 + c1 * 2 + (1 - c2)) * E;
    for (int e = e_lo; e < e_hi; ++e) {
        const int t = p3_e_tok + e;
        const int64_t b0_off = int64_t((c1 * 2 + (1 - c2)) * E + e) * stride_f;
        const int64_t b1_off = int64_t((1 - c2) * E + e) * stride_f;
        const int64_t b2_off = int64_t(e) * stride_f;
        if (!HAS_LATENT || tid < 384) {
            float mv[8], p0[8], p1[8];
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * 3072LL, tid, mv);
            if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + b0_off) + tid), p0);
            else                     load_f32_8_glc(local_b0, b0_off, tid, p0);
            load_f32_8_glc(local_b1, b1_off, tid, p1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) mv[i] = det_add(det_add(mv[i], p0[i], lt1), p1[i], lt2);
            store_f32_8_uc(p3_b2, b2_off, tid, mv);
        } else if constexpr (HAS_LATENT) {
            float ml[12], p0[12], p1[12];
            load_latent_12_f32(latent_partial_f32, int64_t(t) * 768LL, tid - 384, ml);
            load_f32_12_glc(local_b0, b0_off + 3072LL, tid - 384, p0);
            load_f32_12_glc(local_b1, b1_off + 3072LL, tid - 384, p1);
            #pragma unroll
            for (int i = 0; i < 12; ++i) ml[i] = det_add(det_add(ml[i], p0[i], lt1), p1[i], lt2);
            store_f32_12_uc(p3_b2, b2_off + 3072LL, tid - 384, ml);
        }
    }
    xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, s_rs, 3ULL, static_cast<uint32_t>(nctas), hs);

    // Reduce + AG2 (P3): complete owned Eighth(c0, c1, c2) -> p3_b2[E..2E-1] AND local_b1[4E..5E-1]
    const int my_e_tok = tok_off + (c0 * 4 + c1 * 2 + c2) * E;
    for (int e = e_lo; e < e_hi; ++e) {
        const int t = my_e_tok + e;
        const int64_t b0_off  = int64_t((c1 * 2 + c2) * E + e) * stride_f;
        const int64_t b1_off  = int64_t(c2 * E + e) * stride_f;
        const int64_t b2_off  = int64_t(e) * stride_f;
        const int64_t ag2_off = int64_t(E + e) * stride_f;
        const int64_t own_off = int64_t(4 * E + e) * stride_f;
        if (!HAS_LATENT || tid < 384) {
            float mv[8], p0[8], p1[8], p2[8];
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * 3072LL, tid, mv);
            if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + b0_off) + tid), p0);
            else                     load_f32_8_glc(local_b0, b0_off, tid, p0);
            load_f32_8_glc(local_b1, b1_off, tid, p1);
            load_f32_8_glc(local_b2, b2_off, tid, p2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) mv[i] = det_add(det_add(det_add(mv[i], p0[i], lt1), p1[i], lt2), p2[i], lt3);
            store_f32_8_uc(p3_b2, ag2_off, tid, mv);
            store_f32_8_uc(local_b1, own_off, tid, mv);
        } else if constexpr (HAS_LATENT) {
            float ml[12], p0[12], p1[12], p2[12];
            load_latent_12_f32(latent_partial_f32, int64_t(t) * 768LL, tid - 384, ml);
            load_f32_12_glc(local_b0, b0_off + 3072LL, tid - 384, p0);
            load_f32_12_glc(local_b1, b1_off + 3072LL, tid - 384, p1);
            load_f32_12_glc(local_b2, b2_off + 3072LL, tid - 384, p2);
            #pragma unroll
            for (int i = 0; i < 12; ++i) ml[i] = det_add(det_add(det_add(ml[i], p0[i], lt1), p1[i], lt2), p2[i], lt3);
            store_f32_12_uc(p3_b2, ag2_off + 3072LL, tid - 384, ml);
            store_f32_12_uc(local_b1, own_off + 3072LL, tid - 384, ml);
        }
    }
    xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, s_ag, 1ULL, static_cast<uint32_t>(nctas), hs);

    // AG1 (P2): push Quad(c0, c1) in canonical c2 order -> p2_b1[2E..4E-1]
    for (int e = e_lo; e < e_hi; ++e) {
        const int64_t own_off  = int64_t(4 * E + e) * stride_f;
        const int64_t p3_off   = int64_t(E + e) * stride_f;
        const int64_t dst_own  = int64_t(2 * E + c2 * E + e) * stride_f;
        const int64_t dst_p3   = int64_t(2 * E + (1 - c2) * E + e) * stride_f;
        if (!HAS_LATENT || tid < 384) {
            float u0[8], u1[8];
            load_f32_8_glc(local_b1, own_off, tid, u0);
            load_f32_8_glc(local_b2, p3_off, tid, u1);
            store_f32_8_uc(p2_b1, dst_own, tid, u0);
            store_f32_8_uc(p2_b1, dst_p3, tid, u1);
        } else if constexpr (HAS_LATENT) {
            float l0[12], l1[12];
            load_f32_12_glc(local_b1, own_off + 3072LL, tid - 384, l0);
            load_f32_12_glc(local_b2, p3_off + 3072LL, tid - 384, l1);
            store_f32_12_uc(p2_b1, dst_own + 3072LL, tid - 384, l0);
            store_f32_12_uc(p2_b1, dst_p3 + 3072LL, tid - 384, l1);
        }
    }
    xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, s_ag, 2ULL, static_cast<uint32_t>(nctas), hs);

    // AG0 (P1): push Half(c0) in canonical (c1, c2) order -> p1_b2[2E..6E-1]
    for (int e = e_lo; e < e_hi; ++e) {
        const int64_t own_off  = int64_t(4 * E + e) * stride_f;
        const int64_t p3_off   = int64_t(E + e) * stride_f;
        const int64_t p2_0_off = int64_t(2 * E + e) * stride_f;
        const int64_t p2_1_off = int64_t(3 * E + e) * stride_f;
        const int64_t d_own    = int64_t(2 * E + (c1 * 2 + c2) * E + e) * stride_f;
        const int64_t d_p3     = int64_t(2 * E + (c1 * 2 + (1 - c2)) * E + e) * stride_f;
        const int64_t d_p2_0   = int64_t(2 * E + ((1 - c1) * 2 + 0) * E + e) * stride_f;
        const int64_t d_p2_1   = int64_t(2 * E + ((1 - c1) * 2 + 1) * E + e) * stride_f;
        if (!HAS_LATENT || tid < 384) {
            float u0[8], u1[8];
            load_f32_8_glc(local_b1, own_off, tid, u0);
            load_f32_8_glc(local_b2, p3_off, tid, u1);
            store_f32_8_uc(p1_b2, d_own, tid, u0);
            store_f32_8_uc(p1_b2, d_p3, tid, u1);
            load_f32_8_glc(local_b1, p2_0_off, tid, u0);
            load_f32_8_glc(local_b1, p2_1_off, tid, u1);
            store_f32_8_uc(p1_b2, d_p2_0, tid, u0);
            store_f32_8_uc(p1_b2, d_p2_1, tid, u1);
        } else if constexpr (HAS_LATENT) {
            float l0[12], l1[12];
            load_f32_12_glc(local_b1, own_off + 3072LL, tid - 384, l0);
            load_f32_12_glc(local_b2, p3_off + 3072LL, tid - 384, l1);
            store_f32_12_uc(p1_b2, d_own + 3072LL, tid - 384, l0);
            store_f32_12_uc(p1_b2, d_p3 + 3072LL, tid - 384, l1);
            load_f32_12_glc(local_b1, p2_0_off + 3072LL, tid - 384, l0);
            load_f32_12_glc(local_b1, p2_1_off + 3072LL, tid - 384, l1);
            store_f32_12_uc(p1_b2, d_p2_0 + 3072LL, tid - 384, l0);
            store_f32_12_uc(p1_b2, d_p2_1 + 3072LL, tid - 384, l1);
        }
    }
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, s_ag, 3ULL, static_cast<uint32_t>(nctas), hs);

    // Balanced Fused WideRes Epilogue over all 8*E tokens
    const int my_eig = c0 * 4 + c1 * 2 + c2;
    const int p3_eig = c0 * 4 + c1 * 2 + (1 - c2);
    for (int lt = t_lo; lt < t_hi; ++lt) {
        const int eig = lt / E;
        const int e   = lt - eig * E;
        const float* src_buf = local_b2;
        int src_slot = 0;
        if (eig == my_eig) {
            src_buf = local_b1; src_slot = 4 * E + e;
        } else if (eig == p3_eig) {
            src_buf = local_b2; src_slot = E + e;
        } else if ((eig >> 2) == c0) {
            src_buf = local_b1; src_slot = 2 * E + (eig & 1) * E + e;
        } else {
            src_buf = local_b2; src_slot = 2 * E + (eig & 3) * E + e;
        }

        const int t = tok_off + lt;
        const int64_t src_off = int64_t(src_slot) * stride_f;
        float v_main[8], v_lat[12];
        uint4 si_reg[3];
        if (!HAS_LATENT || tid < 384) {
            load_f32_8_glc(src_buf, src_off, tid, v_main);
            if (single_stream) {
                si_reg[0] = streams_in[int64_t(t) * 384LL + tid];
            } else {
                const uint4* sb = streams_in + int64_t(t) * (3LL * 384LL);
                si_reg[0] = sb[0 * 384 + tid];
                si_reg[1] = sb[1 * 384 + tid];
                si_reg[2] = sb[2 * 384 + tid];
            }
        } else if constexpr (HAS_LATENT) {
            load_f32_12_glc(src_buf, src_off + 3072LL, tid - 384, v_lat);
        }
        fused_wide_epilogue_3072<HAS_LATENT>(
            v_main, v_lat, t, tid, single_stream, (extra_before_ar == 0 && extra_bf16 != nullptr), extra_bf16,
            si_reg, nw1_reg, nw2_reg, lnw_reg, write_logit, retention_logit, streams_out,
            do_read1, read_logit1, out1_bf16, do_read2, read_logit2, out2_bf16,
            do_lat_norm, latent_out_bf16, max_forget, eps, s_wave1, s_wave2);
        if (do_read1 || do_read2) __syncthreads();
    }

    xgmi_pf_exit_barrier<8>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, s_ag, static_cast<uint32_t>(nctas), hs);
}

// TP=4 Direct-Link Tree Prefill Wide AR (100% 1-hop xGMI + BF16_HOP0 + ZERO double reload + Hub signals Leaf before epilogue!)
template <bool HAS_LATENT, bool IS_HUB, bool BF16_HOP0>
__global__ __launch_bounds__(HAS_LATENT ? 448 : 384)
void xgmi_ar_wide_prefill_tree4_3072_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p1_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags, uint64_t* __restrict__ p2_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const float* __restrict__ latent_partial_f32, const uint16_t* __restrict__ latent_norm_w,
    uint16_t* __restrict__ latent_out_bf16,
    const uint4* __restrict__ streams_in,
    const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ retention_logit,
    uint4* __restrict__ streams_out,
    const uint16_t* __restrict__ read_logit1, const uint4* __restrict__ norm_w1, uint4* __restrict__ out1_bf16,
    const uint16_t* __restrict__ read_logit2, const uint4* __restrict__ norm_w2, uint4* __restrict__ out2_bf16,
    int32_t tok_off, int32_t chunk_toks, float max_forget, float eps
) {
    __shared__ uint64_t s_seq;
    __shared__ float s_wave1[6], s_wave2[6];
    const int bid = int(blockIdx.x), tid = int(threadIdx.x), nctas = int(gridDim.x);
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq = s_seq;

    const int64_t stride_f = HAS_LATENT ? 3840LL : 3072LL;
    const int t_lo = int((int64_t(bid) * chunk_toks) / nctas);
    const int t_hi = int((int64_t(bid + 1) * chunk_toks) / nctas);

    const bool single_stream = (write_logit == nullptr && retention_logit == nullptr);
    const bool do_read1      = (norm_w1 != nullptr && out1_bf16 != nullptr && (single_stream || read_logit1 != nullptr));
    const bool do_read2      = (norm_w2 != nullptr && out2_bf16 != nullptr && (single_stream || read_logit2 != nullptr));
    const bool do_lat_norm   = HAS_LATENT && (latent_norm_w != nullptr && latent_out_bf16 != nullptr);

    uint4 nw1_reg = make_uint4(0, 0, 0, 0), nw2_reg = make_uint4(0, 0, 0, 0);
    float lnw_reg[12];
    if (!HAS_LATENT || tid < 384) {
        if (do_read1) nw1_reg = norm_w1[tid];
        if (do_read2) nw2_reg = norm_w2[tid];
    } else if constexpr (HAS_LATENT) {
        if (do_lat_norm) load_bf16_12(latent_norm_w, tid - 384, lnw_reg);
    }

    xgmi_pf_tree4_entry_barrier<IS_HUB>(local_flags, p1_flags, p2_flags, seq, static_cast<uint32_t>(nctas));

    if constexpr (!IS_HUB) {
        // Leaf -> Hub over 200 GB/s intra-card xGMI (2x less traffic when BF16_HOP0!)
        for (int lt = t_lo; lt < t_hi; ++lt) {
            const int t = tok_off + lt;
            const int64_t buf_base = int64_t(lt) * stride_f;
            if (!HAS_LATENT || tid < 384) {
                if constexpr (BF16_HOP0) {
                    const uint4 raw = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + int64_t(t) * 3072LL)[tid];
                    glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + buf_base) + tid, raw);
                } else {
                    float v[8];
                    load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * 3072LL, tid, v);
                    store_f32_8_uc(p1_b0, buf_base, tid, v);
                }
            } else if constexpr (HAS_LATENT) {
                float l[12];
                load_latent_12_f32(latent_partial_f32, int64_t(t) * 768LL, tid - 384, l);
                store_f32_12_uc(p1_b0, buf_base + 3072LL, tid - 384, l);
            }
        }
        xgmi_pf_signal_then_wait_diff(local_flags, p1_flags, kU64PfData0, kU64PfData2, seq, 1ULL, static_cast<uint32_t>(nctas));

        for (int lt = t_lo; lt < t_hi; ++lt) {
            const int t = tok_off + lt;
            const int64_t buf_base = int64_t(lt) * stride_f;
            float v_main[8], v_lat[12];
            uint4 si_reg[3];
            if (!HAS_LATENT || tid < 384) {
                load_f32_8_glc(local_b2, buf_base, tid, v_main);
                if (single_stream) {
                    si_reg[0] = streams_in[int64_t(t) * 384LL + tid];
                } else {
                    const uint4* sb = streams_in + int64_t(t) * (3LL * 384LL);
                    si_reg[0] = sb[0 * 384 + tid];
                    si_reg[1] = sb[1 * 384 + tid];
                    si_reg[2] = sb[2 * 384 + tid];
                }
            } else if constexpr (HAS_LATENT) {
                load_f32_12_glc(local_b2, buf_base + 3072LL, tid - 384, v_lat);
            }
            fused_wide_epilogue_3072<HAS_LATENT>(
                v_main, v_lat, t, tid, single_stream, (extra_before_ar == 0 && extra_bf16 != nullptr), extra_bf16,
                si_reg, nw1_reg, nw2_reg, lnw_reg, write_logit, retention_logit, streams_out,
                do_read1, read_logit1, out1_bf16, do_read2, read_logit2, out2_bf16,
                do_lat_norm, latent_out_bf16, max_forget, eps, s_wave1, s_wave2);
            if (do_read1 || do_read2) __syncthreads();
        }
    } else {
        const bool lt1 = (lt_mask & 1u) != 0u;
        const bool lt2 = (lt_mask & 2u) != 0u;
        xgmi_pf_wait_only(local_flags, kU64PfData0, seq, 1ULL, static_cast<uint32_t>(nctas));

        // Hub sums (self + leaf) ONCE, writes to peer Hub (p2_b1) AND caches pair sum in local_b0 (eliminates double reload!)
        for (int lt = t_lo; lt < t_hi; ++lt) {
            const int t = tok_off + lt;
            const int64_t buf_base = int64_t(lt) * stride_f;
            if (!HAS_LATENT || tid < 384) {
                float v[8], p[8];
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * 3072LL, tid, v);
                if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + buf_base) + tid), p);
                else                     load_f32_8_glc(local_b0, buf_base, tid, p);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt1);
                store_f32_8_uc(p2_b1, buf_base, tid, v);
                store_f32_8_uc(local_b0, buf_base, tid, v);
            } else if constexpr (HAS_LATENT) {
                float l[12], p[12];
                load_latent_12_f32(latent_partial_f32, int64_t(t) * 768LL, tid - 384, l);
                load_f32_12_glc(local_b0, buf_base + 3072LL, tid - 384, p);
                #pragma unroll
                for (int i = 0; i < 12; ++i) l[i] = det_add(l[i], p[i], lt1);
                store_f32_12_uc(p2_b1, buf_base + 3072LL, tid - 384, l);
                store_f32_12_uc(local_b0, buf_base + 3072LL, tid - 384, l);
            }
        }
        xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, seq, 2ULL, static_cast<uint32_t>(nctas));

        // Hub completes 4-GPU sum (from cached local_b0 + local_b1!), sends p1_b2 -> Leaf, AND signals Leaf BEFORE epilogue!
        for (int lt = t_lo; lt < t_hi; ++lt) {
            const int64_t buf_base = int64_t(lt) * stride_f;
            if (!HAS_LATENT || tid < 384) {
                float a[8], b[8];
                load_f32_8_glc(local_b0, buf_base, tid, a);
                load_f32_8_glc(local_b1, buf_base, tid, b);
                #pragma unroll
                for (int i = 0; i < 8; ++i) a[i] = det_add(a[i], b[i], lt2);
                store_f32_8_uc(p1_b2, buf_base, tid, a);
                store_f32_8_uc(local_b2, buf_base, tid, a);
            } else if constexpr (HAS_LATENT) {
                float a[12], b[12];
                load_f32_12_glc(local_b0, buf_base + 3072LL, tid - 384, a);
                load_f32_12_glc(local_b1, buf_base + 3072LL, tid - 384, b);
                #pragma unroll
                for (int i = 0; i < 12; ++i) a[i] = det_add(a[i], b[i], lt2);
                store_f32_12_uc(p1_b2, buf_base + 3072LL, tid - 384, a);
                store_f32_12_uc(local_b2, buf_base + 3072LL, tid - 384, a);
            }
        }
        xgmi_pf_signal_only(local_flags, p1_flags, kU64PfData2, seq, 3ULL, static_cast<uint32_t>(nctas));

        // Hub runs WideRes epilogue in parallel with Leaf!
        for (int lt = t_lo; lt < t_hi; ++lt) {
            const int t = tok_off + lt;
            const int64_t buf_base = int64_t(lt) * stride_f;
            float v_main[8], v_lat[12];
            uint4 si_reg[3];
            if (!HAS_LATENT || tid < 384) {
                load_f32_8_glc(local_b2, buf_base, tid, v_main);
                if (single_stream) {
                    si_reg[0] = streams_in[int64_t(t) * 384LL + tid];
                } else {
                    const uint4* sb = streams_in + int64_t(t) * (3LL * 384LL);
                    si_reg[0] = sb[0 * 384 + tid];
                    si_reg[1] = sb[1 * 384 + tid];
                    si_reg[2] = sb[2 * 384 + tid];
                }
            } else if constexpr (HAS_LATENT) {
                load_f32_12_glc(local_b2, buf_base + 3072LL, tid - 384, v_lat);
            }
            fused_wide_epilogue_3072<HAS_LATENT>(
                v_main, v_lat, t, tid, single_stream, (extra_before_ar == 0 && extra_bf16 != nullptr), extra_bf16,
                si_reg, nw1_reg, nw2_reg, lnw_reg, write_logit, retention_logit, streams_out,
                do_read1, read_logit1, out1_bf16, do_read2, read_logit2, out2_bf16,
                do_lat_norm, latent_out_bf16, max_forget, eps, s_wave1, s_wave2);
            if (do_read1 || do_read2) __syncthreads();
        }
    }

    xgmi_pf_tree4_exit_barrier<IS_HUB>(local_flags, p1_flags, p2_flags, seq_counter_dev, seq, static_cast<uint32_t>(nctas));
}
// ============================================================================
__device__ __forceinline__ void prefetch_hc_epilogue_2048(
    int t, int tid, bool do_hc, bool do_norm,
    const uint16_t* __restrict__ h_in_bf16, const float* __restrict__ inj_w_f32,
    const uint16_t* __restrict__ next_hc_norm_w,
    uint4 h_in_reg[4], float iw_reg[4], uint4 nw_reg[4]
) {
    if (do_hc) {
        const uint4* hi = reinterpret_cast<const uint4*>(h_in_bf16 + int64_t(t) * 8192LL);
        const float* iw = inj_w_f32 + int64_t(t) * 4;
        #pragma unroll
        for (int s = 0; s < 4; ++s) { h_in_reg[s] = hi[s * 256 + tid]; iw_reg[s] = iw[s]; }
        if (do_norm) {
            const uint4* nw = reinterpret_cast<const uint4*>(next_hc_norm_w);
            #pragma unroll
            for (int s = 0; s < 4; ++s) nw_reg[s] = nw[s * 256 + tid];
        }
    }
}

__device__ __forceinline__ void fused_hc_epilogue_2048(
    const float y[8], int t, int tid, bool do_hc, bool do_norm,
    uint16_t* __restrict__ y_out_bf16, uint16_t* __restrict__ h_out_bf16,
    uint16_t* __restrict__ h_norm_out_bf16,
    uint4 h_in_reg[4], const float iw_reg[4], const uint4 nw_reg[4],
    float eps, float s_wave4[16]
) {
    if (y_out_bf16 != nullptr) {
        reinterpret_cast<uint4*>(y_out_bf16 + int64_t(t) * 2048LL)[tid] = pack_f32_to_u4_bf16(y);
    }
    if (do_hc) {
        // Reuse h_in_reg[s] in-place for packed BF16 h_next -> saves 16 VGPRs, 0 spills, 0-ULP bit-exact!
        uint4* ho = reinterpret_cast<uint4*>(h_out_bf16 + int64_t(t) * 8192LL);
        const int wave = tid >> 6, lane = tid & 63;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float hf[8], hn[8];
            unpack_u4_bf16_to_f32(h_in_reg[s], hf);
            const float w_inj = iw_reg[s];
            #pragma unroll
            for (int i = 0; i < 8; ++i) hn[i] = fmaf(y[i], w_inj, hf[i]);
            const uint4 packed = pack_f32_to_u4_bf16(hn);
            h_in_reg[s] = packed;
            ho[s * 256 + tid] = packed;
            if (do_norm) {
                float xb[8], sq = 0.0f;
                unpack_u4_bf16_to_f32(packed, xb);
                #pragma unroll
                for (int i = 0; i < 8; ++i) sq += xb[i] * xb[i];
                const float ws = warp_sum_f32(sq);
                if (lane == 0) s_wave4[s * 4 + wave] = ws;
            }
        }
        if (do_norm) {
            __syncthreads();
            uint4* hn_base = reinterpret_cast<uint4*>(h_norm_out_bf16 + int64_t(t) * 8192LL);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float tot = (s_wave4[s * 4 + 0] + s_wave4[s * 4 + 1]) + (s_wave4[s * 4 + 2] + s_wave4[s * 4 + 3]);
                const float inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);
                float xb[8], nw[8], nf[8];
                unpack_u4_bf16_to_f32(h_in_reg[s], xb);
                unpack_u4_bf16_to_f32(nw_reg[s], nw);
                #pragma unroll
                for (int i = 0; i < 8; ++i) nf[i] = (xb[i] * inv_rms) * (1.0f + nw[i]);
                hn_base[s * 256 + tid] = pack_f32_to_u4_bf16(nf);
            }
        }
    }
}

__global__ __launch_bounds__(256)
void hc_tp1_2048_kernel(
    const void* __restrict__ partial_in, int32_t in_is_f32, const void* __restrict__ shared_in_bf16,
    uint16_t* __restrict__ y_out_bf16,
    const uint16_t* __restrict__ h_in_bf16, const float* __restrict__ inj_w_f32,
    uint16_t* __restrict__ h_out_bf16, const uint16_t* __restrict__ next_hc_norm_w,
    uint16_t* __restrict__ h_norm_out_bf16, int32_t num_tokens, float eps
) {
    __shared__ float s_wave4[16];
    const int t = int(blockIdx.x), tid = int(threadIdx.x);
    if (t >= num_tokens) return;
    const bool do_hc   = (h_in_bf16 != nullptr && h_out_bf16 != nullptr && inj_w_f32 != nullptr);
    const bool do_norm = do_hc && (h_norm_out_bf16 != nullptr && next_hc_norm_w != nullptr);
    float y[8];
    load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(t) * 2048LL, tid, y);
    uint4 hi_r[4], nw_r[4]; float iw_r[4];
    prefetch_hc_epilogue_2048(t, tid, do_hc, do_norm, h_in_bf16, inj_w_f32, next_hc_norm_w, hi_r, iw_r, nw_r);
    fused_hc_epilogue_2048(y, t, tid, do_hc, do_norm, y_out_bf16, h_out_bf16, h_norm_out_bf16, hi_r, iw_r, nw_r, eps, s_wave4);
}

__global__ __launch_bounds__(256)
void hc_tp1_generic_kernel(
    const void* __restrict__ partial_in, int32_t in_is_f32, const void* __restrict__ shared_in_bf16,
    uint16_t* __restrict__ y_out_bf16,
    const uint16_t* __restrict__ h_in_bf16, const float* __restrict__ inj_w_f32,
    uint16_t* __restrict__ h_out_bf16, const uint16_t* __restrict__ next_hc_norm_w,
    uint16_t* __restrict__ h_norm_out_bf16, int32_t num_tokens, int32_t H, float eps
) {
    __shared__ float s_wave[4];
    const int t = int(blockIdx.x), tid = int(threadIdx.x);
    if (t >= num_tokens) return;
    const bool do_hc   = (h_in_bf16 != nullptr && h_out_bf16 != nullptr && inj_w_f32 != nullptr);
    const bool do_norm = do_hc && (h_norm_out_bf16 != nullptr && next_hc_norm_w != nullptr);
    const int64_t base = int64_t(t) * H;

    const bool vec8 = ((H & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(partial_in) & 15u) == 0u) &&
                      (shared_in_bf16 == nullptr || (reinterpret_cast<uintptr_t>(shared_in_bf16) & 15u) == 0u) &&
                      (y_out_bf16 == nullptr || (reinterpret_cast<uintptr_t>(y_out_bf16) & 15u) == 0u) &&
                      (!do_hc || (((reinterpret_cast<uintptr_t>(h_in_bf16) & 15u) == 0u) &&
                                  ((reinterpret_cast<uintptr_t>(h_out_bf16) & 15u) == 0u))) &&
                      (!do_norm || (((reinterpret_cast<uintptr_t>(next_hc_norm_w) & 15u) == 0u) &&
                                    ((reinterpret_cast<uintptr_t>(h_norm_out_bf16) & 15u) == 0u)));

    if (vec8) {
        const int H8 = H >> 3;
        if (y_out_bf16 != nullptr) {
            uint4* yo4 = reinterpret_cast<uint4*>(y_out_bf16 + base);
            for (int i8 = tid; i8 < H8; i8 += 256) {
                float y[8];
                load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, base, i8, y);
                yo4[i8] = pack_f32_to_u4_bf16(y);
            }
        }
        if (do_hc) {
            const float* iw = inj_w_f32 + int64_t(t) * 4;
            for (int s = 0; s < 4; ++s) {
                const float wi = iw[s];
                const int64_t hb8 = (int64_t(t) * 4 + s) * H8;
                const uint4* hi4 = reinterpret_cast<const uint4*>(h_in_bf16) + hb8;
                uint4*       ho4 = reinterpret_cast<uint4*>(h_out_bf16) + hb8;
                float sq = 0.0f;
                for (int i8 = tid; i8 < H8; i8 += 256) {
                    float y[8], hf[8], hn[8];
                    load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, base, i8, y);
                    unpack_u4_bf16_to_f32(hi4[i8], hf);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) hn[i] = fmaf(y[i], wi, hf[i]);
                    const uint4 hnp = pack_f32_to_u4_bf16(hn);
                    ho4[i8] = hnp;
                    if (do_norm) {
                        float xb[8];
                        unpack_u4_bf16_to_f32(hnp, xb);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) sq += xb[i] * xb[i];
                    }
                }
                if (do_norm) {
                    const float inv_rms = rsqrtf(block_sum_256(sq, s_wave) / float(H) + eps);
                    const uint4* nw4  = reinterpret_cast<const uint4*>(next_hc_norm_w) + int64_t(s) * H8;
                    uint4*       hno4 = reinterpret_cast<uint4*>(h_norm_out_bf16) + hb8;
                    for (int i8 = tid; i8 < H8; i8 += 256) {
                        float xb[8], nw[8], nf[8];
                        unpack_u4_bf16_to_f32(ho4[i8], xb);
                        unpack_u4_bf16_to_f32(nw4[i8], nw);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) nf[i] = (xb[i] * inv_rms) * (1.0f + nw[i]);
                        hno4[i8] = pack_f32_to_u4_bf16(nf);
                    }
                }
            }
        }
        return;
    }

    const float* pf = static_cast<const float*>(partial_in);
    const uint16_t* pb = static_cast<const uint16_t*>(partial_in);
    const uint16_t* sh = static_cast<const uint16_t*>(shared_in_bf16);
    if (y_out_bf16 != nullptr) {
        for (int d = tid; d < H; d += 256) {
            float y = in_is_f32 ? pf[base + d] : bf16_to_f32(pb[base + d]);
            if (sh) y += bf16_to_f32(sh[base + d]);
            y_out_bf16[base + d] = f32_to_bf16_rne(y);
        }
    }
    if (do_hc) {
        const float* iw = inj_w_f32 + int64_t(t) * 4;
        for (int s = 0; s < 4; ++s) {
            const float wi = iw[s];
            const int64_t hb = (int64_t(t) * 4 + s) * H;
            float sq = 0.0f;
            for (int d = tid; d < H; d += 256) {
                float y = in_is_f32 ? pf[base + d] : bf16_to_f32(pb[base + d]);
                if (sh) y += bf16_to_f32(sh[base + d]);
                uint16_t hnb = f32_to_bf16_rne(bf16_to_f32(h_in_bf16[hb + d]) + y * wi);
                h_out_bf16[hb + d] = hnb;
                if (do_norm) { float xb = bf16_to_f32(hnb); sq += xb * xb; }
            }
            if (do_norm) {
                const float inv_rms = rsqrtf(block_sum_256(sq, s_wave) / float(H) + eps);
                for (int d = tid; d < H; d += 256) {
                    const float xb = bf16_to_f32(h_out_bf16[hb + d]);
                    const float nw = bf16_to_f32(next_hc_norm_w[int64_t(s) * H + d]);
                    h_norm_out_bf16[hb + d] = f32_to_bf16_rne((xb * inv_rms) * (1.0f + nw));
                }
            }
        }
    }
}

template <int TP_SIZE, bool SINGLE_TOK, bool BF16_HOP0>
__global__ __launch_bounds__(256)
void xgmi_ar_hc_decode_2048_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask, int64_t ring_dim,
    const void* __restrict__ partial_in, int32_t in_is_f32, const void* __restrict__ shared_in_bf16,
    uint16_t* __restrict__ y_out_bf16,
    const uint16_t* __restrict__ h_in_bf16, const float* __restrict__ inj_w_f32,
    uint16_t* __restrict__ h_out_bf16, const uint16_t* __restrict__ next_hc_norm_w,
    uint16_t* __restrict__ h_norm_out_bf16, float eps
) {
    __shared__ float s_wave4[16];
    const int bid   = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int fslot = SINGLE_TOK ? 0 : cta_flag_slot(bid);
    const int tid   = int(threadIdx.x);
    const bool hs   = (lt_mask & kLtHostStaged) != 0u;
    const uint64_t seq =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    const int64_t ring_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid) * ring_dim;
    const bool do_hc   = (h_in_bf16 != nullptr && h_out_bf16 != nullptr && inj_w_f32 != nullptr);
    const bool do_norm = do_hc && (h_norm_out_bf16 != nullptr && next_hc_norm_w != nullptr);
    uint4 hi_r[4], nw_r[4]; float iw_r[4];

    float v[8];
    [[maybe_unused]] uint4 raw_bf16 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (BF16_HOP0) {
        raw_bf16 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + int64_t(bid) * 2048LL)[tid];
        glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + ring_base) + tid, raw_bf16);
    } else {
        load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(bid) * 2048LL, tid, v);
        store_f32_8_uc(p1_b0, ring_base, tid, v);
    }
    wave_drain_vmcnt();
    __syncthreads();
    if constexpr (TP_SIZE == 2) {
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data0 + fslot], seq, hs);
        if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(raw_bf16, v);
        prefetch_hc_epilogue_2048(bid, tid, do_hc, do_norm, h_in_bf16, inj_w_f32, next_hc_norm_w, hi_r, iw_r, nw_r);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fslot], seq, hs);
    } else {
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data0 + fslot], seq, hs);
        if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(raw_bf16, v);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fslot], seq, hs);
    }
    __syncthreads();
    {
        float pv[8];
        if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + ring_base) + tid), pv);
        else                     load_f32_8_glc(local_b0, ring_base, tid, pv);
        const bool lt1 = (lt_mask & 1u) != 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], pv[i], lt1);
    }
    if constexpr (TP_SIZE >= 4) {
        store_f32_8_uc(p2_b1, ring_base, tid, v);
        wave_drain_vmcnt();
        __syncthreads();
        if constexpr (TP_SIZE == 4) {
            if (tid == 0) xgmi_signal_uc64(&p2_flags[kU64Data1 + fslot], seq, hs);
            prefetch_hc_epilogue_2048(bid, tid, do_hc, do_norm, h_in_bf16, inj_w_f32, next_hc_norm_w, hi_r, iw_r, nw_r);
            if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data1 + fslot], seq, hs);
        } else {
            if (tid == 0) { xgmi_signal_uc64(&p2_flags[kU64Data1 + fslot], seq, hs); xgmi_wait_ge_uc64(&local_flags[kU64Data1 + fslot], seq, hs); }
        }
        __syncthreads();
        float pv[8]; load_f32_8_glc(local_b1, ring_base, tid, pv);
        const bool lt2 = (lt_mask & 2u) != 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], pv[i], lt2);
    }
    if constexpr (TP_SIZE >= 8) {
        store_f32_8_uc(p3_b2, ring_base, tid, v);
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) xgmi_signal_uc64(&p3_flags[kU64Data2 + fslot], seq, hs);
        prefetch_hc_epilogue_2048(bid, tid, do_hc, do_norm, h_in_bf16, inj_w_f32, next_hc_norm_w, hi_r, iw_r, nw_r);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data2 + fslot], seq, hs);
        __syncthreads();
        float pv[8]; load_f32_8_glc(local_b2, ring_base, tid, pv);
        const bool lt3 = (lt_mask & 4u) != 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], pv[i], lt3);
    }

    if constexpr (SINGLE_TOK) {
        if (tid == 0) {
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    fused_hc_epilogue_2048(v, bid, tid, do_hc, do_norm, y_out_bf16, h_out_bf16, h_norm_out_bf16, hi_r, iw_r, nw_r, eps, s_wave4);

    if constexpr (!SINGLE_TOK) {
        __syncthreads();
        if (tid == 0) {
            uint32_t done = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64LocalDone), 1u,
                                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (done == static_cast<uint32_t>(gridDim.x)) {
                __hip_atomic_store(u32_ptr(local_flags, kU64LocalDone), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// 1-Shot Direct All-to-All FullMesh Qwen4 HC Decode (1 RTT for MI300X/MI325X/MI355X FULL_MESH4/8, 0-ULP bit-exact!)
template <int TP_SIZE, bool SINGLE_TOK, bool BF16_HOP0>
__global__ __launch_bounds__(256)
void xgmi_ar_hc_decode_fullmesh_2048_kernel(
    PeerPtrTable8 tbl, int32_t my_rank,
    uint64_t* __restrict__ seq_counter_dev, int64_t ring_dim,
    const void* __restrict__ partial_in, int32_t in_is_f32, const void* __restrict__ shared_in_bf16,
    uint16_t* __restrict__ y_out_bf16,
    const uint16_t* __restrict__ h_in_bf16, const float* __restrict__ inj_w_f32,
    uint16_t* __restrict__ h_out_bf16, const uint16_t* __restrict__ next_hc_norm_w,
    uint16_t* __restrict__ h_norm_out_bf16, float eps
) {
    __shared__ float s_wave4[16];
    const int bid = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int tid = int(threadIdx.x);
    uint64_t* local_flags = select_peer8(tbl.flags, my_rank);
    float*    local_b0    = static_cast<float*>(select_peer8(tbl.b0, my_rank));
    const uint64_t seq =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    const int64_t slot_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid * TP_SIZE) * ring_dim;
    const int64_t dst_off   = slot_base + int64_t(my_rank) * ring_dim;

    const bool do_hc   = (h_in_bf16 != nullptr && h_out_bf16 != nullptr && inj_w_f32 != nullptr);
    const bool do_norm = do_hc && (h_norm_out_bf16 != nullptr && next_hc_norm_w != nullptr);
    uint4 hi_r[4], nw_r[4]; float iw_r[4];

    float v[8];
    [[maybe_unused]] uint4 raw_bf16 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (BF16_HOP0) {
        raw_bf16 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + int64_t(bid) * 2048LL)[tid];
    } else {
        load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(bid) * 2048LL, tid, v);
    }
    #pragma unroll
    for (int d = 0; d < TP_SIZE; ++d) {
        if (d != my_rank) {
            float* dst_b0 = static_cast<float*>(select_peer8(tbl.b0, d));
            if constexpr (BF16_HOP0) glc_slc_store_u4(reinterpret_cast<uint4*>(dst_b0 + dst_off) + tid, raw_bf16);
            else                     store_f32_8_uc(dst_b0, dst_off, tid, v);
        }
    }
    wave_drain_vmcnt();
    __syncthreads();

    if (tid < TP_SIZE && tid != my_rank) {
        uint64_t* dst_fl = select_peer8(tbl.flags, tid);
        xgmi_signal_uc64(&dst_fl[kU64Data0 + fullmesh_flag_slot<TP_SIZE, SINGLE_TOK>(bid, my_rank)], seq);
    }
    if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(raw_bf16, v);
    prefetch_hc_epilogue_2048(bid, tid, do_hc, do_norm, h_in_bf16, inj_w_f32, next_hc_norm_w, hi_r, iw_r, nw_r);
    if (tid < TP_SIZE && tid != my_rank) {
        xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fullmesh_flag_slot<TP_SIZE, SINGLE_TOK>(bid, tid)], seq);
    }
    __syncthreads();

    // Low-VGPR exact binary-tree reduction in canonical rank order (0+1)+(2+3) [+ ((4+5)+(6+7))] -> 0 spills!
    {
        auto load_rk = [&](int rk, float out[8]) {
            if (rk == my_rank) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) out[i] = v[i];
            } else {
                const int64_t roff = slot_base + int64_t(rk) * ring_dim;
                if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + roff) + tid), out);
                else                     load_f32_8_glc(local_b0, roff, tid, out);
            }
        };
        float a[8], b[8], acc0[8];
        load_rk(0, a); load_rk(1, b);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc0[i] = a[i] + b[i];
        load_rk(2, a); load_rk(3, b);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc0[i] = acc0[i] + (a[i] + b[i]);
        if constexpr (TP_SIZE == 8) {
            float acc1[8];
            load_rk(4, a); load_rk(5, b);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc1[i] = a[i] + b[i];
            load_rk(6, a); load_rk(7, b);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc0[i] = acc0[i] + (acc1[i] + (a[i] + b[i]));
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = acc0[i];
    }

    if constexpr (SINGLE_TOK) {
        if (tid == 0) {
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    fused_hc_epilogue_2048(v, bid, tid, do_hc, do_norm, y_out_bf16, h_out_bf16, h_norm_out_bf16, hi_r, iw_r, nw_r, eps, s_wave4);

    if constexpr (!SINGLE_TOK) {
        __syncthreads();
        if (tid == 0) {
            uint32_t done = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64LocalDone), 1u,
                                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (done == static_cast<uint32_t>(gridDim.x)) {
                __hip_atomic_store(u32_ptr(local_flags, kU64LocalDone), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// TP=4 Direct-Link Tree Qwen4 HC Decode (100% 1-hop weight-15 links + BF16_HOP0 + overlapped prefetch!)
template <bool SINGLE_TOK, bool IS_HUB, bool BF16_HOP0>
__global__ __launch_bounds__(256)
void xgmi_ar_hc_decode_tree4_2048_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p1_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags, uint64_t* __restrict__ p2_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask, int64_t ring_dim,
    const void* __restrict__ partial_in, int32_t in_is_f32, const void* __restrict__ shared_in_bf16,
    uint16_t* __restrict__ y_out_bf16,
    const uint16_t* __restrict__ h_in_bf16, const float* __restrict__ inj_w_f32,
    uint16_t* __restrict__ h_out_bf16, const uint16_t* __restrict__ next_hc_norm_w,
    uint16_t* __restrict__ h_norm_out_bf16, float eps
) {
    __shared__ float s_wave4[16];
    const int bid   = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int fslot = SINGLE_TOK ? 0 : cta_flag_slot(bid);
    const int tid   = int(threadIdx.x);
    const uint64_t seq =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    const int64_t ring_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid) * ring_dim;
    const bool do_hc   = (h_in_bf16 != nullptr && h_out_bf16 != nullptr && inj_w_f32 != nullptr);
    const bool do_norm = do_hc && (h_norm_out_bf16 != nullptr && next_hc_norm_w != nullptr);
    uint4 hi_r[4], nw_r[4]; float iw_r[4];

    float v[8];
    [[maybe_unused]] uint4 raw_bf16 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (BF16_HOP0 && !IS_HUB) {
        raw_bf16 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + int64_t(bid) * 2048LL)[tid];
    } else {
        load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(bid) * 2048LL, tid, v);
    }

    if constexpr (!IS_HUB) {
        if constexpr (BF16_HOP0) glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + ring_base) + tid, raw_bf16);
        else                     store_f32_8_uc(p1_b0, ring_base, tid, v);
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data0 + fslot], seq);
        prefetch_hc_epilogue_2048(bid, tid, do_hc, do_norm, h_in_bf16, inj_w_f32, next_hc_norm_w, hi_r, iw_r, nw_r);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data2 + fslot], seq);
        __syncthreads();
        load_f32_8_glc(local_b2, ring_base, tid, v);
    } else {
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fslot], seq);
        __syncthreads();
        {
            float pv[8];
            if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + ring_base) + tid), pv);
            else                     load_f32_8_glc(local_b0, ring_base, tid, pv);
            const bool lt1 = (lt_mask & 1u) != 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], pv[i], lt1);
            store_f32_8_uc(p2_b1, ring_base, tid, v);
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) xgmi_signal_uc64(&p2_flags[kU64Data1 + fslot], seq);
        prefetch_hc_epilogue_2048(bid, tid, do_hc, do_norm, h_in_bf16, inj_w_f32, next_hc_norm_w, hi_r, iw_r, nw_r);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data1 + fslot], seq);
        __syncthreads();
        {
            float pv[8]; load_f32_8_glc(local_b1, ring_base, tid, pv);
            const bool lt2 = (lt_mask & 2u) != 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], pv[i], lt2);
            store_f32_8_uc(p1_b2, ring_base, tid, v);
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data2 + fslot], seq);
    }

    if constexpr (SINGLE_TOK) {
        if (tid == 0) {
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    fused_hc_epilogue_2048(v, bid, tid, do_hc, do_norm, y_out_bf16, h_out_bf16, h_norm_out_bf16, hi_r, iw_r, nw_r, eps, s_wave4);

    if constexpr (!SINGLE_TOK) {
        __syncthreads();
        if (tid == 0) {
            uint32_t done = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64LocalDone), 1u,
                                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (done == static_cast<uint32_t>(gridDim.x)) {
                __hip_atomic_store(u32_ptr(local_flags, kU64LocalDone), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// Prefill Qwen4 HC AR (chunked 16B uint4/float4 pipeline, BF16_HOP0 + hoisted norm weights + host_staged safe!)
template <int TP_SIZE, bool BF16_HOP0>
__global__ __launch_bounds__(256)
void xgmi_ar_hc_prefill_2048_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask,
    const void* __restrict__ partial_in, int32_t in_is_f32, const void* __restrict__ shared_in_bf16,
    uint16_t* __restrict__ y_out_bf16,
    const uint16_t* __restrict__ h_in_bf16, const float* __restrict__ inj_w_f32,
    uint16_t* __restrict__ h_out_bf16, const uint16_t* __restrict__ next_hc_norm_w,
    uint16_t* __restrict__ h_norm_out_bf16,
    int32_t tok_off, int32_t chunk_toks, float eps
) {
    __shared__ float s_wave4[16];
    const int bid = int(blockIdx.x), tid = int(threadIdx.x), nctas = int(gridDim.x);
    const bool hs = (lt_mask & kLtHostStaged) != 0u;
    const uint64_t seq =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    const int t_lo = int((int64_t(bid) * chunk_toks) / nctas);
    const int t_hi = int((int64_t(bid + 1) * chunk_toks) / nctas);
    const bool lt1 = (lt_mask & 1u) != 0u, lt2 = (lt_mask & 2u) != 0u, lt3 = (lt_mask & 4u) != 0u;
    const bool do_hc   = (h_in_bf16 != nullptr && h_out_bf16 != nullptr && inj_w_f32 != nullptr);
    const bool do_norm = do_hc && (h_norm_out_bf16 != nullptr && next_hc_norm_w != nullptr);

    // Hoist 4x norm weights once per CTA!
    uint4 nw_r[4];
    if (do_norm) {
        const uint4* nw = reinterpret_cast<const uint4*>(next_hc_norm_w);
        #pragma unroll
        for (int s = 0; s < 4; ++s) nw_r[s] = nw[s * 256 + tid];
    }

    xgmi_pf_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq, static_cast<uint32_t>(nctas), hs);

    for (int lt = t_lo; lt < t_hi; ++lt) {
        const int t = tok_off + lt;
        const int64_t bo = int64_t(lt) * 2048LL;
        if constexpr (BF16_HOP0) {
            const uint4 raw = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + int64_t(t) * 2048LL)[tid];
            glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + bo) + tid, raw);
        } else {
            float v[8];
            load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(t) * 2048LL, tid, v);
            store_f32_8_uc(p1_b0, bo, tid, v);
        }
    }
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, seq, 1ULL, static_cast<uint32_t>(nctas), hs);

    if constexpr (TP_SIZE >= 4) {
        for (int lt = t_lo; lt < t_hi; ++lt) {
            const int t = tok_off + lt;
            const int64_t bo = int64_t(lt) * 2048LL;
            float v[8], p[8];
            load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(t) * 2048LL, tid, v);
            if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + bo) + tid), p);
            else                     load_f32_8_glc(local_b0, bo, tid, p);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt1);
            store_f32_8_uc(p2_b1, bo, tid, v);
            store_f32_8_uc(local_b0, bo, tid, v);
        }
        xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, seq, 2ULL, static_cast<uint32_t>(nctas), hs);
    }
    if constexpr (TP_SIZE >= 8) {
        for (int lt = t_lo; lt < t_hi; ++lt) {
            const int64_t bo = int64_t(lt) * 2048LL;
            float v[8], p[8];
            load_f32_8_glc(local_b0, bo, tid, v);
            load_f32_8_glc(local_b1, bo, tid, p);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt2);
            store_f32_8_uc(p3_b2, bo, tid, v);
            store_f32_8_uc(local_b1, bo, tid, v);
        }
        xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, seq, 3ULL, static_cast<uint32_t>(nctas), hs);
    }

    for (int lt = t_lo; lt < t_hi; ++lt) {
        const int t = tok_off + lt;
        const int64_t bo = int64_t(lt) * 2048LL;
        float v[8], p[8];
        if constexpr (TP_SIZE == 2) {
            load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(t) * 2048LL, tid, v);
            if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + bo) + tid), p);
            else                     load_f32_8_glc(local_b0, bo, tid, p);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt1);
        } else if constexpr (TP_SIZE == 4) {
            load_f32_8_glc(local_b0, bo, tid, v);
            load_f32_8_glc(local_b1, bo, tid, p);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt2);
        } else {
            load_f32_8_glc(local_b1, bo, tid, v);
            load_f32_8_glc(local_b2, bo, tid, p);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt3);
        }
        uint4 hi_r[4]; float iw_r[4];
        if (do_hc) {
            const uint4* hi = reinterpret_cast<const uint4*>(h_in_bf16 + int64_t(t) * 8192LL);
            const float* iw = inj_w_f32 + int64_t(t) * 4;
            #pragma unroll
            for (int s = 0; s < 4; ++s) { hi_r[s] = hi[s * 256 + tid]; iw_r[s] = iw[s]; }
        }
        fused_hc_epilogue_2048(v, t, tid, do_hc, do_norm, y_out_bf16, h_out_bf16, h_norm_out_bf16, hi_r, iw_r, nw_r, eps, s_wave4);
        if (do_norm) __syncthreads();
    }

    xgmi_pf_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq, static_cast<uint32_t>(nctas), hs);
}

// TP=4 Direct-Link Tree Prefill Qwen4 HC AR (100% 1-hop xGMI + BF16_HOP0 + hoisted norm weights + Hub signals Leaf before epilogue!)
template <bool IS_HUB, bool BF16_HOP0>
__global__ __launch_bounds__(256)
void xgmi_ar_hc_prefill_tree4_2048_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p1_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags, uint64_t* __restrict__ p2_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask,
    const void* __restrict__ partial_in, int32_t in_is_f32, const void* __restrict__ shared_in_bf16,
    uint16_t* __restrict__ y_out_bf16,
    const uint16_t* __restrict__ h_in_bf16, const float* __restrict__ inj_w_f32,
    uint16_t* __restrict__ h_out_bf16, const uint16_t* __restrict__ next_hc_norm_w,
    uint16_t* __restrict__ h_norm_out_bf16,
    int32_t tok_off, int32_t chunk_toks, float eps
) {
    __shared__ float s_wave4[16];
    const int bid = int(blockIdx.x), tid = int(threadIdx.x), nctas = int(gridDim.x);
    const uint64_t seq =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    const int t_lo = int((int64_t(bid) * chunk_toks) / nctas);
    const int t_hi = int((int64_t(bid + 1) * chunk_toks) / nctas);
    const bool do_hc   = (h_in_bf16 != nullptr && h_out_bf16 != nullptr && inj_w_f32 != nullptr);
    const bool do_norm = do_hc && (h_norm_out_bf16 != nullptr && next_hc_norm_w != nullptr);

    uint4 nw_r[4];
    if (do_norm) {
        const uint4* nw = reinterpret_cast<const uint4*>(next_hc_norm_w);
        #pragma unroll
        for (int s = 0; s < 4; ++s) nw_r[s] = nw[s * 256 + tid];
    }

    xgmi_pf_tree4_entry_barrier<IS_HUB>(local_flags, p1_flags, p2_flags, seq, static_cast<uint32_t>(nctas));

    if constexpr (!IS_HUB) {
        for (int lt = t_lo; lt < t_hi; ++lt) {
            const int t = tok_off + lt;
            const int64_t bo = int64_t(lt) * 2048LL;
            if constexpr (BF16_HOP0) {
                const uint4 raw = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + int64_t(t) * 2048LL)[tid];
                glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + bo) + tid, raw);
            } else {
                float v[8];
                load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(t) * 2048LL, tid, v);
                store_f32_8_uc(p1_b0, bo, tid, v);
            }
        }
        xgmi_pf_signal_then_wait_diff(local_flags, p1_flags, kU64PfData0, kU64PfData2, seq, 1ULL, static_cast<uint32_t>(nctas));

        for (int lt = t_lo; lt < t_hi; ++lt) {
            const int t = tok_off + lt;
            const int64_t bo = int64_t(lt) * 2048LL;
            float v[8];
            load_f32_8_glc(local_b2, bo, tid, v);
            uint4 hi_r[4]; float iw_r[4];
            if (do_hc) {
                const uint4* hi = reinterpret_cast<const uint4*>(h_in_bf16 + int64_t(t) * 8192LL);
                const float* iw = inj_w_f32 + int64_t(t) * 4;
                #pragma unroll
                for (int s = 0; s < 4; ++s) { hi_r[s] = hi[s * 256 + tid]; iw_r[s] = iw[s]; }
            }
            fused_hc_epilogue_2048(v, t, tid, do_hc, do_norm, y_out_bf16, h_out_bf16, h_norm_out_bf16, hi_r, iw_r, nw_r, eps, s_wave4);
            if (do_norm) __syncthreads();
        }
    } else {
        const bool lt1 = (lt_mask & 1u) != 0u;
        const bool lt2 = (lt_mask & 2u) != 0u;
        xgmi_pf_wait_only(local_flags, kU64PfData0, seq, 1ULL, static_cast<uint32_t>(nctas));

        for (int lt = t_lo; lt < t_hi; ++lt) {
            const int t = tok_off + lt;
            const int64_t bo = int64_t(lt) * 2048LL;
            float v[8], p[8];
            load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(t) * 2048LL, tid, v);
            if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + bo) + tid), p);
            else                     load_f32_8_glc(local_b0, bo, tid, p);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt1);
            store_f32_8_uc(p2_b1, bo, tid, v);
            store_f32_8_uc(local_b0, bo, tid, v);
        }
        xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, seq, 2ULL, static_cast<uint32_t>(nctas));

        for (int lt = t_lo; lt < t_hi; ++lt) {
            const int64_t bo = int64_t(lt) * 2048LL;
            float a[8], b[8];
            load_f32_8_glc(local_b0, bo, tid, a);
            load_f32_8_glc(local_b1, bo, tid, b);
            #pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = det_add(a[i], b[i], lt2);
            store_f32_8_uc(p1_b2, bo, tid, a);
            store_f32_8_uc(local_b2, bo, tid, a);
        }
        xgmi_pf_signal_only(local_flags, p1_flags, kU64PfData2, seq, 3ULL, static_cast<uint32_t>(nctas));

        for (int lt = t_lo; lt < t_hi; ++lt) {
            const int t = tok_off + lt;
            const int64_t bo = int64_t(lt) * 2048LL;
            float v[8];
            load_f32_8_glc(local_b2, bo, tid, v);
            uint4 hi_r[4]; float iw_r[4];
            if (do_hc) {
                const uint4* hi = reinterpret_cast<const uint4*>(h_in_bf16 + int64_t(t) * 8192LL);
                const float* iw = inj_w_f32 + int64_t(t) * 4;
                #pragma unroll
                for (int s = 0; s < 4; ++s) { hi_r[s] = hi[s * 256 + tid]; iw_r[s] = iw[s]; }
            }
            fused_hc_epilogue_2048(v, t, tid, do_hc, do_norm, y_out_bf16, h_out_bf16, h_norm_out_bf16, hi_r, iw_r, nw_r, eps, s_wave4);
            if (do_norm) __syncthreads();
        }
    }

    xgmi_pf_tree4_exit_barrier<IS_HUB>(local_flags, p1_flags, p2_flags, seq_counter_dev, seq, static_cast<uint32_t>(nctas));
}

// Token-Partitioned FP32-Exact Hypercube RS+AG Prefill Qwen4 HC AR for TP=4 (2.0x less inter-OAM bytes, 0-ULP exact!)
template <bool BF16_HOP0>
__global__ __launch_bounds__(256)
void xgmi_ar_hc_prefill_rsag_tp4_2048_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,
    float* __restrict__ p2_b2,    float* __restrict__ p1_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags, uint64_t* __restrict__ p2_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask, int32_t cube_coord,
    const void* __restrict__ partial_in, int32_t in_is_f32, const void* __restrict__ shared_in_bf16,
    uint16_t* __restrict__ y_out_bf16,
    const uint16_t* __restrict__ h_in_bf16, const float* __restrict__ inj_w_f32,
    uint16_t* __restrict__ h_out_bf16, const uint16_t* __restrict__ next_hc_norm_w,
    uint16_t* __restrict__ h_norm_out_bf16,
    int32_t tok_off, int32_t chunk_toks, float eps
) {
    __shared__ float s_wave4[16];
    const int bid = int(blockIdx.x), tid = int(threadIdx.x), nctas = int(gridDim.x);
    const bool hs = (lt_mask & kLtHostStaged) != 0u;
    const uint64_t s_rs =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    const uint64_t s_ag = s_rs + 1ULL;

    const int Q  = chunk_toks >> 2;
    const int c0 = cube_coord & 1;
    const int c1 = (cube_coord >> 1) & 1;
    const bool lt1 = (lt_mask & 1u) != 0u;
    const bool lt2 = (lt_mask & 2u) != 0u;
    const bool do_hc   = (h_in_bf16 != nullptr && h_out_bf16 != nullptr && inj_w_f32 != nullptr);
    const bool do_norm = do_hc && (h_norm_out_bf16 != nullptr && next_hc_norm_w != nullptr);

    uint4 nw_r[4];
    if (do_norm) {
        const uint4* nw = reinterpret_cast<const uint4*>(next_hc_norm_w);
        #pragma unroll
        for (int s = 0; s < 4; ++s) nw_r[s] = nw[s * 256 + tid];
    }

    xgmi_pf_entry_barrier<4>(local_flags, p1_flags, p2_flags, local_flags, s_rs, static_cast<uint32_t>(nctas), hs);

    const int h_lo = int((int64_t(bid) * (2 * Q)) / nctas);
    const int h_hi = int((int64_t(bid + 1) * (2 * Q)) / nctas);
    const int q_lo = int((int64_t(bid) * Q) / nctas);
    const int q_hi = int((int64_t(bid + 1) * Q) / nctas);
    const int t_lo = int((int64_t(bid) * chunk_toks) / nctas);
    const int t_hi = int((int64_t(bid + 1) * chunk_toks) / nctas);

    // RS0 (P1): send Half(1 - c0) [2Q tokens] -> p1_b0[0..2Q-1]
    const int other_h_tok = tok_off + (1 - c0) * (2 * Q);
    for (int i = h_lo; i < h_hi; ++i) {
        const int t = other_h_tok + i;
        const int64_t bo = int64_t(i) * 2048LL;
        if constexpr (BF16_HOP0) {
            const uint4 raw = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + int64_t(t) * 2048LL)[tid];
            glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + bo) + tid, raw);
        } else {
            float v[8];
            load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(t) * 2048LL, tid, v);
            store_f32_8_uc(p1_b0, bo, tid, v);
        }
    }
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, s_rs, 1ULL, static_cast<uint32_t>(nctas), hs);

    // RS1 (P2): reduce Quad(c0, 1 - c1) [Q tokens] -> p2_b1[0..Q-1]
    const int p2_q_tok = tok_off + (c0 * 2 + (1 - c1)) * Q;
    for (int q = q_lo; q < q_hi; ++q) {
        const int t = p2_q_tok + q;
        const int64_t b0_off = int64_t((1 - c1) * Q + q) * 2048LL;
        const int64_t b1_off = int64_t(q) * 2048LL;
        float mv[8], pv[8];
        load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(t) * 2048LL, tid, mv);
        if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + b0_off) + tid), pv);
        else                     load_f32_8_glc(local_b0, b0_off, tid, pv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) mv[i] = det_add(mv[i], pv[i], lt1);
        store_f32_8_uc(p2_b1, b1_off, tid, mv);
    }
    xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, s_rs, 2ULL, static_cast<uint32_t>(nctas), hs);

    // Reduce + AG1 (P2): complete owned Quad(c0, c1) -> p2_b2[0..Q-1] AND local_b2[3Q..4Q-1]
    const int my_q_tok = tok_off + (c0 * 2 + c1) * Q;
    for (int q = q_lo; q < q_hi; ++q) {
        const int t = my_q_tok + q;
        const int64_t b0_off  = int64_t(c1 * Q + q) * 2048LL;
        const int64_t b1_off  = int64_t(q) * 2048LL;
        const int64_t own_off = int64_t(3 * Q + q) * 2048LL;
        float mv[8], p0[8], p1[8];
        load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(t) * 2048LL, tid, mv);
        if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + b0_off) + tid), p0);
        else                     load_f32_8_glc(local_b0, b0_off, tid, p0);
        load_f32_8_glc(local_b1, b1_off, tid, p1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) mv[i] = det_add(det_add(mv[i], p0[i], lt1), p1[i], lt2);
        store_f32_8_uc(p2_b2, b1_off, tid, mv);
        store_f32_8_uc(local_b2, own_off, tid, mv);
    }
    xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, s_ag, 1ULL, static_cast<uint32_t>(nctas), hs);

    // AG0 (P1): push Half(c0) in canonical c1 order -> p1_b2[Q..3Q-1]
    for (int q = q_lo; q < q_hi; ++q) {
        const int64_t own_off  = int64_t(3 * Q + q) * 2048LL;
        const int64_t peer_off = int64_t(q) * 2048LL;
        const int64_t dst_own  = int64_t(Q + c1 * Q + q) * 2048LL;
        const int64_t dst_peer = int64_t(Q + (1 - c1) * Q + q) * 2048LL;
        float u0[8], u1[8];
        load_f32_8_glc(local_b2, own_off, tid, u0);
        load_f32_8_glc(local_b2, peer_off, tid, u1);
        store_f32_8_uc(p1_b2, dst_own, tid, u0);
        store_f32_8_uc(p1_b2, dst_peer, tid, u1);
    }
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, s_ag, 2ULL, static_cast<uint32_t>(nctas), hs);

    // Balanced Fused HC Epilogue over all 4*Q tokens
    const int my_quad = c0 * 2 + c1;
    const int p2_quad = c0 * 2 + (1 - c1);
    for (int lt = t_lo; lt < t_hi; ++lt) {
        const int quad = lt / Q;
        const int q    = lt - quad * Q;
        int src_tok_slot;
        if (quad == my_quad)      src_tok_slot = 3 * Q + q;
        else if (quad == p2_quad) src_tok_slot = q;
        else                      src_tok_slot = Q + (quad & 1) * Q + q;

        const int t = tok_off + lt;
        float v[8];
        load_f32_8_glc(local_b2, int64_t(src_tok_slot) * 2048LL, tid, v);
        uint4 hi_r[4]; float iw_r[4];
        if (do_hc) {
            const uint4* hi = reinterpret_cast<const uint4*>(h_in_bf16 + int64_t(t) * 8192LL);
            const float* iw = inj_w_f32 + int64_t(t) * 4;
            #pragma unroll
            for (int s = 0; s < 4; ++s) { hi_r[s] = hi[s * 256 + tid]; iw_r[s] = iw[s]; }
        }
        fused_hc_epilogue_2048(v, t, tid, do_hc, do_norm, y_out_bf16, h_out_bf16, h_norm_out_bf16, hi_r, iw_r, nw_r, eps, s_wave4);
        if (do_norm) __syncthreads();
    }

    xgmi_pf_exit_barrier<4>(local_flags, p1_flags, p2_flags, local_flags, seq_counter_dev, s_ag, static_cast<uint32_t>(nctas), hs);
}

// Token-Partitioned FP32-Exact Hypercube / Twisted-Cube RS+AG Prefill Qwen4 HC AR for TP=8 (2.67x less inter-OAM bytes!)
template <bool BF16_HOP0>
__global__ __launch_bounds__(256)
void xgmi_ar_hc_prefill_rsag_tp8_2048_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p3_b2,
    float* __restrict__ p1_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask, int32_t cube_coord,
    const void* __restrict__ partial_in, int32_t in_is_f32, const void* __restrict__ shared_in_bf16,
    uint16_t* __restrict__ y_out_bf16,
    const uint16_t* __restrict__ h_in_bf16, const float* __restrict__ inj_w_f32,
    uint16_t* __restrict__ h_out_bf16, const uint16_t* __restrict__ next_hc_norm_w,
    uint16_t* __restrict__ h_norm_out_bf16,
    int32_t tok_off, int32_t chunk_toks, float eps
) {
    __shared__ float s_wave4[16];
    const int bid = int(blockIdx.x), tid = int(threadIdx.x), nctas = int(gridDim.x);
    const bool hs = (lt_mask & kLtHostStaged) != 0u;
    const uint64_t s_rs =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    const uint64_t s_ag = s_rs + 1ULL;

    const int E  = chunk_toks >> 3;
    const int c0 = cube_coord & 1;
    const int c1 = (cube_coord >> 1) & 1;
    const int c2 = (cube_coord >> 2) & 1;
    const bool lt1 = (lt_mask & 1u) != 0u;
    const bool lt2 = (lt_mask & 2u) != 0u;
    const bool lt3 = (lt_mask & 4u) != 0u;
    const bool do_hc   = (h_in_bf16 != nullptr && h_out_bf16 != nullptr && inj_w_f32 != nullptr);
    const bool do_norm = do_hc && (h_norm_out_bf16 != nullptr && next_hc_norm_w != nullptr);

    uint4 nw_r[4];
    if (do_norm) {
        const uint4* nw = reinterpret_cast<const uint4*>(next_hc_norm_w);
        #pragma unroll
        for (int s = 0; s < 4; ++s) nw_r[s] = nw[s * 256 + tid];
    }

    xgmi_pf_entry_barrier<8>(local_flags, p1_flags, p2_flags, p3_flags, s_rs, static_cast<uint32_t>(nctas), hs);

    const int h_lo = int((int64_t(bid) * (4 * E)) / nctas);
    const int h_hi = int((int64_t(bid + 1) * (4 * E)) / nctas);
    const int q_lo = int((int64_t(bid) * (2 * E)) / nctas);
    const int q_hi = int((int64_t(bid + 1) * (2 * E)) / nctas);
    const int e_lo = int((int64_t(bid) * E) / nctas);
    const int e_hi = int((int64_t(bid + 1) * E) / nctas);
    const int t_lo = int((int64_t(bid) * chunk_toks) / nctas);
    const int t_hi = int((int64_t(bid + 1) * chunk_toks) / nctas);

    // RS0 (P1): send Half(1 - c0) [4E tokens] -> p1_b0[0..4E-1]
    const int other_h_tok = tok_off + (1 - c0) * (4 * E);
    for (int i = h_lo; i < h_hi; ++i) {
        const int t = other_h_tok + i;
        const int64_t bo = int64_t(i) * 2048LL;
        if constexpr (BF16_HOP0) {
            const uint4 raw = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + int64_t(t) * 2048LL)[tid];
            glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + bo) + tid, raw);
        } else {
            float v[8];
            load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(t) * 2048LL, tid, v);
            store_f32_8_uc(p1_b0, bo, tid, v);
        }
    }
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, s_rs, 1ULL, static_cast<uint32_t>(nctas), hs);

    // RS1 (P2): reduce Quad(c0, 1 - c1) [2E tokens] -> p2_b1[0..2E-1]
    const int p2_q_tok = tok_off + (c0 * 4 + (1 - c1) * 2) * E;
    for (int q = q_lo; q < q_hi; ++q) {
        const int t = p2_q_tok + q;
        const int64_t b0_off = int64_t((1 - c1) * (2 * E) + q) * 2048LL;
        const int64_t b1_off = int64_t(q) * 2048LL;
        float mv[8], p0[8];
        load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(t) * 2048LL, tid, mv);
        if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + b0_off) + tid), p0);
        else                     load_f32_8_glc(local_b0, b0_off, tid, p0);
        #pragma unroll
        for (int i = 0; i < 8; ++i) mv[i] = det_add(mv[i], p0[i], lt1);
        store_f32_8_uc(p2_b1, b1_off, tid, mv);
    }
    xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, s_rs, 2ULL, static_cast<uint32_t>(nctas), hs);

    // RS2 (P3): reduce Eighth(c0, c1, 1 - c2) [E tokens] -> p3_b2[0..E-1]
    const int p3_e_tok = tok_off + (c0 * 4 + c1 * 2 + (1 - c2)) * E;
    for (int e = e_lo; e < e_hi; ++e) {
        const int t = p3_e_tok + e;
        const int64_t b0_off = int64_t((c1 * 2 + (1 - c2)) * E + e) * 2048LL;
        const int64_t b1_off = int64_t((1 - c2) * E + e) * 2048LL;
        const int64_t b2_off = int64_t(e) * 2048LL;
        float mv[8], p0[8], p1[8];
        load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(t) * 2048LL, tid, mv);
        if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + b0_off) + tid), p0);
        else                     load_f32_8_glc(local_b0, b0_off, tid, p0);
        load_f32_8_glc(local_b1, b1_off, tid, p1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) mv[i] = det_add(det_add(mv[i], p0[i], lt1), p1[i], lt2);
        store_f32_8_uc(p3_b2, b2_off, tid, mv);
    }
    xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, s_rs, 3ULL, static_cast<uint32_t>(nctas), hs);

    // Reduce + AG2 (P3): complete owned Eighth(c0, c1, c2) -> p3_b2[E..2E-1] AND local_b1[4E..5E-1]
    const int my_e_tok = tok_off + (c0 * 4 + c1 * 2 + c2) * E;
    for (int e = e_lo; e < e_hi; ++e) {
        const int t = my_e_tok + e;
        const int64_t b0_off  = int64_t((c1 * 2 + c2) * E + e) * 2048LL;
        const int64_t b1_off  = int64_t(c2 * E + e) * 2048LL;
        const int64_t b2_off  = int64_t(e) * 2048LL;
        const int64_t ag2_off = int64_t(E + e) * 2048LL;
        const int64_t own_off = int64_t(4 * E + e) * 2048LL;
        float mv[8], p0[8], p1[8], p2[8];
        load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(t) * 2048LL, tid, mv);
        if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + b0_off) + tid), p0);
        else                     load_f32_8_glc(local_b0, b0_off, tid, p0);
        load_f32_8_glc(local_b1, b1_off, tid, p1);
        load_f32_8_glc(local_b2, b2_off, tid, p2);
        #pragma unroll
        for (int i = 0; i < 8; ++i) mv[i] = det_add(det_add(det_add(mv[i], p0[i], lt1), p1[i], lt2), p2[i], lt3);
        store_f32_8_uc(p3_b2, ag2_off, tid, mv);
        store_f32_8_uc(local_b1, own_off, tid, mv);
    }
    xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, s_ag, 1ULL, static_cast<uint32_t>(nctas), hs);

    // AG1 (P2): push Quad(c0, c1) in canonical c2 order -> p2_b1[2E..4E-1]
    for (int e = e_lo; e < e_hi; ++e) {
        const int64_t own_off  = int64_t(4 * E + e) * 2048LL;
        const int64_t p3_off   = int64_t(E + e) * 2048LL;
        const int64_t dst_own  = int64_t(2 * E + c2 * E + e) * 2048LL;
        const int64_t dst_p3   = int64_t(2 * E + (1 - c2) * E + e) * 2048LL;
        float u0[8], u1[8];
        load_f32_8_glc(local_b1, own_off, tid, u0);
        load_f32_8_glc(local_b2, p3_off, tid, u1);
        store_f32_8_uc(p2_b1, dst_own, tid, u0);
        store_f32_8_uc(p2_b1, dst_p3, tid, u1);
    }
    xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, s_ag, 2ULL, static_cast<uint32_t>(nctas), hs);

    // AG0 (P1): push Half(c0) in canonical (c1, c2) order -> p1_b2[2E..6E-1]
    for (int e = e_lo; e < e_hi; ++e) {
        const int64_t own_off  = int64_t(4 * E + e) * 2048LL;
        const int64_t p3_off   = int64_t(E + e) * 2048LL;
        const int64_t p2_0_off = int64_t(2 * E + e) * 2048LL;
        const int64_t p2_1_off = int64_t(3 * E + e) * 2048LL;
        const int64_t d_own    = int64_t(2 * E + (c1 * 2 + c2) * E + e) * 2048LL;
        const int64_t d_p3     = int64_t(2 * E + (c1 * 2 + (1 - c2)) * E + e) * 2048LL;
        const int64_t d_p2_0   = int64_t(2 * E + ((1 - c1) * 2 + 0) * E + e) * 2048LL;
        const int64_t d_p2_1   = int64_t(2 * E + ((1 - c1) * 2 + 1) * E + e) * 2048LL;
        float u0[8], u1[8];
        load_f32_8_glc(local_b1, own_off, tid, u0);
        load_f32_8_glc(local_b2, p3_off, tid, u1);
        store_f32_8_uc(p1_b2, d_own, tid, u0);
        store_f32_8_uc(p1_b2, d_p3, tid, u1);
        load_f32_8_glc(local_b1, p2_0_off, tid, u0);
        load_f32_8_glc(local_b1, p2_1_off, tid, u1);
        store_f32_8_uc(p1_b2, d_p2_0, tid, u0);
        store_f32_8_uc(p1_b2, d_p2_1, tid, u1);
    }
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, s_ag, 3ULL, static_cast<uint32_t>(nctas), hs);

    // Balanced Fused HC Epilogue over all 8*E tokens
    const int my_eig = c0 * 4 + c1 * 2 + c2;
    const int p3_eig = c0 * 4 + c1 * 2 + (1 - c2);
    for (int lt = t_lo; lt < t_hi; ++lt) {
        const int eig = lt / E;
        const int e   = lt - eig * E;
        const float* src_buf = local_b2;
        int src_slot = 0;
        if (eig == my_eig) {
            src_buf = local_b1; src_slot = 4 * E + e;
        } else if (eig == p3_eig) {
            src_buf = local_b2; src_slot = E + e;
        } else if ((eig >> 2) == c0) {
            src_buf = local_b1; src_slot = 2 * E + (eig & 1) * E + e;
        } else {
            src_buf = local_b2; src_slot = 2 * E + (eig & 3) * E + e;
        }

        const int t = tok_off + lt;
        float v[8];
        load_f32_8_glc(src_buf, int64_t(src_slot) * 2048LL, tid, v);
        uint4 hi_r[4]; float iw_r[4];
        if (do_hc) {
            const uint4* hi = reinterpret_cast<const uint4*>(h_in_bf16 + int64_t(t) * 8192LL);
            const float* iw = inj_w_f32 + int64_t(t) * 4;
            #pragma unroll
            for (int s = 0; s < 4; ++s) { hi_r[s] = hi[s * 256 + tid]; iw_r[s] = iw[s]; }
        }
        fused_hc_epilogue_2048(v, t, tid, do_hc, do_norm, y_out_bf16, h_out_bf16, h_norm_out_bf16, hi_r, iw_r, nw_r, eps, s_wave4);
        if (do_norm) __syncthreads();
    }

    xgmi_pf_exit_barrier<8>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, s_ag, static_cast<uint32_t>(nctas), hs);
}

// ============================================================================
// 8. Fused xGMI AR + 4-Stream DSV4.1 mHC Post + Collapse + RMSNorm + Aux Mean
//    (with last-hop overlapped prefetch of res_in_4h & norm_w + Tree4 + BF16_HOP0!)
// ============================================================================
__device__ __forceinline__ void prefetch_mhc_epilogue_5120(
    int t, int tid, bool do_norm,
    const uint4* __restrict__ res_in_4h,
    const uint4* __restrict__ norm_w,
    uint4 r_in_reg[4], uint4& nw_reg
) {
    constexpr int H8 = 640;
    const uint4* r_base = res_in_4h + int64_t(t) * (4LL * H8);
    r_in_reg[0] = r_base[0 * H8 + tid];
    r_in_reg[1] = r_base[1 * H8 + tid];
    r_in_reg[2] = r_base[2 * H8 + tid];
    r_in_reg[3] = r_base[3 * H8 + tid];
    if (do_norm) nw_reg = norm_w[tid];
}

__device__ __forceinline__ void fused_mhc_epilogue_5120_prefetched(
    const float v[8], int t, int tid,
    const uint4 r_in_reg[4], const uint4 nw_reg,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    bool do_norm,
    uint4*       __restrict__ res_out_4h,
    uint4*       __restrict__ out_normed,
    uint4*       __restrict__ aux_staging,
    int32_t aux_slot, float eps, float s_sum[10]
) {
    constexpr int H8 = 640;
    const float* pm = post_mix + int64_t(t) * 4;
    const float* cm = comb_mix + int64_t(t) * 16;
    const float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
    const float c00 = cm[0], c01 = cm[4], c02 = cm[8],  c03 = cm[12];
    const float c10 = cm[1], c11 = cm[5], c12 = cm[9],  c13 = cm[13];
    const float c20 = cm[2], c21 = cm[6], c22 = cm[10], c23 = cm[14];
    const float c30 = cm[3], c31 = cm[7], c32 = cm[11], c33 = cm[15];

    const bool do_aux  = (aux_staging != nullptr && aux_slot >= 0 && aux_slot < 3);
    float pr0 = 0.0f, pr1 = 0.0f, pr2 = 0.0f, pr3 = 0.0f;
    if (do_norm) {
        const float* pr = pre_mix + int64_t(t) * 4;
        pr0 = pr[0]; pr1 = pr[1]; pr2 = pr[2]; pr3 = pr[3];
    }

    // Compact pair-by-pair unpack & pack keeps live VGPRs minimal (~48 VGPRs, 0 spills!)
    uint4 out0, out1, out2, out3, out_aux;
    float col_v[8];
    float local_sq = 0.0f;

    auto process_pair = [&](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                            int m_lo, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3, uint32_t& oaux) {
        const float fa0 = bf16_to_f32(uint16_t(w0 & 0xFFFFu)), fb0 = bf16_to_f32(uint16_t(w0 >> 16));
        const float fa1 = bf16_to_f32(uint16_t(w1 & 0xFFFFu)), fb1 = bf16_to_f32(uint16_t(w1 >> 16));
        const float fa2 = bf16_to_f32(uint16_t(w2 & 0xFFFFu)), fb2 = bf16_to_f32(uint16_t(w2 >> 16));
        const float fa3 = bf16_to_f32(uint16_t(w3 & 0xFFFFu)), fb3 = bf16_to_f32(uint16_t(w3 >> 16));

        const float xta = bf16_to_f32(f32_to_bf16_rne(v[m_lo]));
        const float a0  = bf16_to_f32(f32_to_bf16_rne(p0 * xta + c00 * fa0 + c01 * fa1 + c02 * fa2 + c03 * fa3));
        const float a1  = bf16_to_f32(f32_to_bf16_rne(p1 * xta + c10 * fa0 + c11 * fa1 + c12 * fa2 + c13 * fa3));
        const float a2  = bf16_to_f32(f32_to_bf16_rne(p2 * xta + c20 * fa0 + c21 * fa1 + c22 * fa2 + c23 * fa3));
        const float a3  = bf16_to_f32(f32_to_bf16_rne(p3 * xta + c30 * fa0 + c31 * fa1 + c32 * fa2 + c33 * fa3));

        const float xtb = bf16_to_f32(f32_to_bf16_rne(v[m_lo + 1]));
        const float b0  = bf16_to_f32(f32_to_bf16_rne(p0 * xtb + c00 * fb0 + c01 * fb1 + c02 * fb2 + c03 * fb3));
        const float b1  = bf16_to_f32(f32_to_bf16_rne(p1 * xtb + c10 * fb0 + c11 * fb1 + c12 * fb2 + c13 * fb3));
        const float b2  = bf16_to_f32(f32_to_bf16_rne(p2 * xtb + c20 * fb0 + c21 * fb1 + c22 * fb2 + c23 * fb3));
        const float b3  = bf16_to_f32(f32_to_bf16_rne(p3 * xtb + c30 * fb0 + c31 * fb1 + c32 * fb2 + c33 * fb3));

        o0 = f32x2_to_bf16x2_rne(a0, b0);
        o1 = f32x2_to_bf16x2_rne(a1, b1);
        o2 = f32x2_to_bf16x2_rne(a2, b2);
        o3 = f32x2_to_bf16x2_rne(a3, b3);
        if (do_aux) {
            oaux = f32x2_to_bf16x2_rne(0.25f * (a0 + a1 + a2 + a3), 0.25f * (b0 + b1 + b2 + b3));
        }
        if (do_norm) {
            const float ca = bf16_to_f32(f32_to_bf16_rne(pr0 * a0 + pr1 * a1 + pr2 * a2 + pr3 * a3));
            const float cb = bf16_to_f32(f32_to_bf16_rne(pr0 * b0 + pr1 * b1 + pr2 * b2 + pr3 * b3));
            col_v[m_lo]     = ca;
            col_v[m_lo + 1] = cb;
            local_sq += ca * ca + cb * cb;
        }
    };

    process_pair(r_in_reg[0].x, r_in_reg[1].x, r_in_reg[2].x, r_in_reg[3].x, 0, out0.x, out1.x, out2.x, out3.x, out_aux.x);
    process_pair(r_in_reg[0].y, r_in_reg[1].y, r_in_reg[2].y, r_in_reg[3].y, 2, out0.y, out1.y, out2.y, out3.y, out_aux.y);
    process_pair(r_in_reg[0].z, r_in_reg[1].z, r_in_reg[2].z, r_in_reg[3].z, 4, out0.z, out1.z, out2.z, out3.z, out_aux.z);
    process_pair(r_in_reg[0].w, r_in_reg[1].w, r_in_reg[2].w, r_in_reg[3].w, 6, out0.w, out1.w, out2.w, out3.w, out_aux.w);

    uint4* o_base = res_out_4h + int64_t(t) * (4LL * H8);
    o_base[0 * H8 + tid] = out0;
    o_base[1 * H8 + tid] = out1;
    o_base[2 * H8 + tid] = out2;
    o_base[3 * H8 + tid] = out3;
    if (do_aux) {
        aux_staging[(int64_t(t) * 3 + aux_slot) * H8 + tid] = out_aux;
    }

    if (do_norm) {
        const int wave = tid >> 6, lane = tid & 63;
        const float ws = warp_sum_f32(local_sq);
        if (lane == 0) s_sum[wave] = ws;
        __syncthreads();
        const float tot_sq = (((((((((0.0f + s_sum[0]) + s_sum[1]) + s_sum[8]) + s_sum[9])
                                + s_sum[2]) + s_sum[3]) + s_sum[4]) + s_sum[5]) + s_sum[6]) + s_sum[7];
        const float rstd = rsqrtf(tot_sq * (1.0f / 5120.0f) + eps);
        float nw[8], out_v[8];
        unpack_u4_bf16_to_f32(nw_reg, nw);
        #pragma unroll
        for (int m = 0; m < 8; ++m) out_v[m] = (col_v[m] * rstd) * nw[m];
        out_normed[int64_t(t) * H8 + tid] = pack_f32_to_u4_bf16(out_v);
    }
}

__device__ __forceinline__ void fused_mhc_epilogue_5120(
    const float v[8], int t, int tid,
    const uint4* __restrict__ res_in_4h,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    const uint4* __restrict__ norm_w,
    uint4*       __restrict__ res_out_4h,
    uint4*       __restrict__ out_normed,
    uint4*       __restrict__ aux_staging,
    int32_t aux_slot, float eps, float s_sum[10]
) {
    const bool do_norm = (pre_mix != nullptr && norm_w != nullptr && out_normed != nullptr);
    uint4 r_in_reg[4], nw_reg = make_uint4(0u, 0u, 0u, 0u);
    prefetch_mhc_epilogue_5120(t, tid, do_norm, res_in_4h, norm_w, r_in_reg, nw_reg);
    fused_mhc_epilogue_5120_prefetched(
        v, t, tid, r_in_reg, nw_reg, post_mix, comb_mix, pre_mix, do_norm,
        res_out_4h, out_normed, aux_staging, aux_slot, eps, s_sum);
}

__global__ __launch_bounds__(640)
void mhc_tp1_5120_kernel(
    const void* __restrict__ partial_in, int32_t in_is_f32, const void* __restrict__ extra_in_bf16,
    const uint4* __restrict__ res_in_4h, const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix, const float* __restrict__ pre_mix,
    const uint4* __restrict__ norm_w, uint4* __restrict__ res_out_4h,
    uint4* __restrict__ out_normed, uint4* __restrict__ aux_staging,
    int32_t aux_slot, int32_t num_tokens, float eps
) {
    __shared__ float s_sum[10];
    const int t = int(blockIdx.x), tid = int(threadIdx.x);
    if (t >= num_tokens) return;
    float v[8];
    load_local_8(partial_in, in_is_f32, extra_in_bf16, 1, int64_t(t) * 5120LL, tid, v);
    fused_mhc_epilogue_5120(v, t, tid, res_in_4h, post_mix, comb_mix, pre_mix, norm_w,
                            res_out_4h, out_normed, aux_staging, aux_slot, eps, s_sum);
}

__global__ __launch_bounds__(256)
void mhc_tp1_generic_kernel(
    const void* __restrict__ partial_in, int32_t in_is_f32, const void* __restrict__ extra_in_bf16,
    const uint16_t* __restrict__ res_in_4h, const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix, const float* __restrict__ pre_mix,
    const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ res_out_4h,
    uint16_t* __restrict__ out_normed, uint16_t* __restrict__ aux_staging,
    int32_t aux_slot, int32_t num_tokens, int32_t H, float eps
) {
    __shared__ float s_wave[4];
    const int t = int(blockIdx.x), tid = int(threadIdx.x);
    if (t >= num_tokens) return;
    const float* pf = static_cast<const float*>(partial_in);
    const uint16_t* pb = static_cast<const uint16_t*>(partial_in);
    const uint16_t* eb = static_cast<const uint16_t*>(extra_in_bf16);
    const float* pm = post_mix + int64_t(t) * 4;
    const float* cm = comb_mix + int64_t(t) * 16;
    const bool do_norm = (pre_mix != nullptr && norm_w != nullptr && out_normed != nullptr);
    const bool do_aux  = (aux_staging != nullptr && aux_slot >= 0 && aux_slot < 3);
    const float* pr = do_norm ? (pre_mix + int64_t(t) * 4) : nullptr;

    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const int64_t idx = int64_t(t) * H + d;
        float x = in_is_f32 ? pf[idx] : bf16_to_f32(pb[idx]);
        if (eb) x += bf16_to_f32(eb[idx]);
        const float xt = bf16_to_f32(f32_to_bf16_rne(x));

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
        const float fb0 = bf16_to_f32(b0), fb1 = bf16_to_f32(b1), fb2 = bf16_to_f32(b2), fb3 = bf16_to_f32(b3);
        if (do_aux) aux_staging[(int64_t(t) * 3 + aux_slot) * H + d] = f32_to_bf16_rne(0.25f * (fb0 + fb1 + fb2 + fb3));
        if (do_norm) {
            const uint16_t cb = f32_to_bf16_rne(pr[0] * fb0 + pr[1] * fb1 + pr[2] * fb2 + pr[3] * fb3);
            out_normed[idx] = cb;
            const float cf = bf16_to_f32(cb);
            sq += cf * cf;
        }
    }
    if (do_norm) {
        const float rstd = rsqrtf(block_sum_256(sq, s_wave) / float(H) + eps);
        for (int d = tid; d < H; d += 256) {
            const int64_t idx = int64_t(t) * H + d;
            out_normed[idx] = f32_to_bf16_rne((bf16_to_f32(out_normed[idx]) * rstd) * bf16_to_f32(norm_w[d]));
        }
    }
}

template <int TP_SIZE, bool SINGLE_TOK, bool BF16_HOP0>
__global__ __launch_bounds__(640)
void xgmi_ar_mhc_decode_5120_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask, int64_t ring_dim,
    const void* __restrict__ partial_in, int32_t in_is_f32, const void* __restrict__ extra_in_bf16,
    const uint4* __restrict__ res_in_4h, const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix, const float* __restrict__ pre_mix,
    const uint4* __restrict__ norm_w, uint4* __restrict__ res_out_4h,
    uint4* __restrict__ out_normed, uint4* __restrict__ aux_staging,
    int32_t aux_slot, float eps
) {
    __shared__ float s_sum[10];
    const int bid   = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int fslot = SINGLE_TOK ? 0 : cta_flag_slot(bid);
    const int tid   = int(threadIdx.x);
    const bool hs   = (lt_mask & kLtHostStaged) != 0u;
    const uint64_t seq =
        __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    const int64_t ring_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid) * ring_dim;
    const bool do_norm = (pre_mix != nullptr && norm_w != nullptr && out_normed != nullptr);
    uint4 r_in_reg[4], nw_reg = make_uint4(0u, 0u, 0u, 0u);

    float v[8];
    [[maybe_unused]] uint4 raw_bf16 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (BF16_HOP0) {
        raw_bf16 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + int64_t(bid) * 5120LL)[tid];
        glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + ring_base) + tid, raw_bf16);
    } else {
        load_local_8(partial_in, in_is_f32, extra_in_bf16, 1, int64_t(bid) * 5120LL, tid, v);
        store_f32_8_uc(p1_b0, ring_base, tid, v);
    }
    wave_drain_vmcnt();
    __syncthreads();
    if constexpr (TP_SIZE == 2) {
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data0 + fslot], seq, hs);
        if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(raw_bf16, v);
        prefetch_mhc_epilogue_5120(bid, tid, do_norm, res_in_4h, norm_w, r_in_reg, nw_reg);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fslot], seq, hs);
    } else {
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data0 + fslot], seq, hs);
        if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(raw_bf16, v);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fslot], seq, hs);
    }
    __syncthreads();
    {
        float pv[8];
        if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + ring_base) + tid), pv);
        else                     load_f32_8_glc(local_b0, ring_base, tid, pv);
        const bool lt1 = (lt_mask & 1u) != 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], pv[i], lt1);
    }
    if constexpr (TP_SIZE >= 4) {
        store_f32_8_uc(p2_b1, ring_base, tid, v);
        wave_drain_vmcnt();
        __syncthreads();
        if constexpr (TP_SIZE == 4) {
            if (tid == 0) xgmi_signal_uc64(&p2_flags[kU64Data1 + fslot], seq, hs);
            prefetch_mhc_epilogue_5120(bid, tid, do_norm, res_in_4h, norm_w, r_in_reg, nw_reg);
            if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data1 + fslot], seq, hs);
        } else {
            if (tid == 0) { xgmi_signal_uc64(&p2_flags[kU64Data1 + fslot], seq, hs); xgmi_wait_ge_uc64(&local_flags[kU64Data1 + fslot], seq, hs); }
        }
        __syncthreads();
        float pv[8]; load_f32_8_glc(local_b1, ring_base, tid, pv);
        const bool lt2 = (lt_mask & 2u) != 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], pv[i], lt2);
    }
    if constexpr (TP_SIZE >= 8) {
        store_f32_8_uc(p3_b2, ring_base, tid, v);
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) xgmi_signal_uc64(&p3_flags[kU64Data2 + fslot], seq, hs);
        prefetch_mhc_epilogue_5120(bid, tid, do_norm, res_in_4h, norm_w, r_in_reg, nw_reg);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data2 + fslot], seq, hs);
        __syncthreads();
        float pv[8]; load_f32_8_glc(local_b2, ring_base, tid, pv);
        const bool lt3 = (lt_mask & 4u) != 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], pv[i], lt3);
    }

    if constexpr (SINGLE_TOK) {
        if (tid == 0) {
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    fused_mhc_epilogue_5120_prefetched(
        v, bid, tid, r_in_reg, nw_reg, post_mix, comb_mix, pre_mix, do_norm,
        res_out_4h, out_normed, aux_staging, aux_slot, eps, s_sum);

    if constexpr (!SINGLE_TOK) {
        if (tid == 0) {
            uint32_t done = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64LocalDone), 1u,
                                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (done == static_cast<uint32_t>(gridDim.x)) {
                __hip_atomic_store(u32_ptr(local_flags, kU64LocalDone), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// TP=4 Direct-Link Tree DSV4.1 mHC Decode (100% 1-hop weight-15 links + BF16_HOP0 + last-hop prefetch!)
template <bool SINGLE_TOK, bool IS_HUB, bool BF16_HOP0>
__global__ __launch_bounds__(640)
void xgmi_ar_mhc_decode_tree4_5120_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p1_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags, uint64_t* __restrict__ p2_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask, int64_t ring_dim,
    const void* __restrict__ partial_in, int32_t in_is_f32, const void* __restrict__ extra_in_bf16,
    const uint4* __restrict__ res_in_4h, const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix, const float* __restrict__ pre_mix,
    const uint4* __restrict__ norm_w, uint4* __restrict__ res_out_4h,
    uint4* __restrict__ out_normed, uint4* __restrict__ aux_staging,
    int32_t aux_slot, float eps
) {
    __shared__ uint64_t s_seq;
    __shared__ float s_sum[10];
    const int bid   = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int fslot = SINGLE_TOK ? 0 : cta_flag_slot(bid);
    const int tid   = int(threadIdx.x);
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    float v[8];
    [[maybe_unused]] uint4 raw_bf16 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (BF16_HOP0 && !IS_HUB) {
        raw_bf16 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + int64_t(bid) * 5120LL)[tid];
    } else {
        load_local_8(partial_in, in_is_f32, extra_in_bf16, 1, int64_t(bid) * 5120LL, tid, v);
    }
    __syncthreads();
    const uint64_t seq = s_seq;
    const int64_t ring_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid) * ring_dim;
    const bool do_norm = (pre_mix != nullptr && norm_w != nullptr && out_normed != nullptr);
    uint4 r_in_reg[4], nw_reg = make_uint4(0u, 0u, 0u, 0u);

    if constexpr (!IS_HUB) {
        if constexpr (BF16_HOP0) glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + ring_base) + tid, raw_bf16);
        else                     store_f32_8_uc(p1_b0, ring_base, tid, v);
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data0 + fslot], seq);
        prefetch_mhc_epilogue_5120(bid, tid, do_norm, res_in_4h, norm_w, r_in_reg, nw_reg);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data2 + fslot], seq);
        __syncthreads();
        load_f32_8_glc(local_b2, ring_base, tid, v);
    } else {
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data0 + fslot], seq);
        __syncthreads();
        {
            float pv[8];
            if constexpr (BF16_HOP0) unpack_u4_bf16_to_f32(glc_load_u4(reinterpret_cast<const uint4*>(local_b0 + ring_base) + tid), pv);
            else                     load_f32_8_glc(local_b0, ring_base, tid, pv);
            const bool lt1 = (lt_mask & 1u) != 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], pv[i], lt1);
            store_f32_8_uc(p2_b1, ring_base, tid, v);
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) xgmi_signal_uc64(&p2_flags[kU64Data1 + fslot], seq);
        prefetch_mhc_epilogue_5120(bid, tid, do_norm, res_in_4h, norm_w, r_in_reg, nw_reg);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data1 + fslot], seq);
        __syncthreads();
        {
            float pv[8]; load_f32_8_glc(local_b1, ring_base, tid, pv);
            const bool lt2 = (lt_mask & 2u) != 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], pv[i], lt2);
            store_f32_8_uc(p1_b2, ring_base, tid, v);
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data2 + fslot], seq);
    }

    fused_mhc_epilogue_5120_prefetched(
        v, bid, tid, r_in_reg, nw_reg, post_mix, comb_mix, pre_mix, do_norm,
        res_out_4h, out_normed, aux_staging, aux_slot, eps, s_sum);

    if constexpr (SINGLE_TOK) {
        if (tid == 0) {
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        __syncthreads();
        if (tid == 0) {
            uint32_t done = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64LocalDone), 1u,
                                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (done == static_cast<uint32_t>(gridDim.x)) {
                __hip_atomic_store(u32_ptr(local_flags, kU64LocalDone), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

template <int TP_SIZE>
__global__ __launch_bounds__(640)
void xgmi_ar_mhc_prefill_5120_kernel(
    float* __restrict__ local_b0, float* __restrict__ local_b1, float* __restrict__ local_b2,
    float* __restrict__ p1_b0,    float* __restrict__ p2_b1,    float* __restrict__ p3_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,    uint64_t* __restrict__ p3_flags,
    uint64_t* __restrict__ seq_counter_dev, uint32_t lt_mask,
    const void* __restrict__ partial_in, int32_t in_is_f32, const void* __restrict__ extra_in_bf16,
    const uint4* __restrict__ res_in_4h, const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix, const float* __restrict__ pre_mix,
    const uint4* __restrict__ norm_w, uint4* __restrict__ res_out_4h,
    uint4* __restrict__ out_normed, uint4* __restrict__ aux_staging,
    int32_t aux_slot, int32_t tok_off, int32_t chunk_toks, float eps
) {
    __shared__ uint64_t s_seq;
    __shared__ float s_sum[10];
    const int bid = int(blockIdx.x), tid = int(threadIdx.x), nctas = int(gridDim.x);
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq = s_seq;
    const bool hs      = (lt_mask & kLtHostStaged) != 0u;

    xgmi_pf_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq, static_cast<uint32_t>(nctas), hs);

    const int t_lo = int((int64_t(bid) * chunk_toks) / nctas);
    const int t_hi = int((int64_t(bid + 1) * chunk_toks) / nctas);
    const bool lt1 = (lt_mask & 1u) != 0u, lt2 = (lt_mask & 2u) != 0u, lt3 = (lt_mask & 4u) != 0u;

    for (int lt = t_lo; lt < t_hi; ++lt) {
        float v[8];
        load_local_8(partial_in, in_is_f32, extra_in_bf16, 1, int64_t(tok_off + lt) * 5120LL, tid, v);
        store_f32_8_uc(p1_b0, int64_t(lt) * 5120LL, tid, v);
    }
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, seq, 1ULL, static_cast<uint32_t>(nctas), hs);

    if constexpr (TP_SIZE >= 4) {
        for (int lt = t_lo; lt < t_hi; ++lt) {
            float v[8], p[8];
            load_local_8(partial_in, in_is_f32, extra_in_bf16, 1, int64_t(tok_off + lt) * 5120LL, tid, v);
            load_f32_8_glc(local_b0, int64_t(lt) * 5120LL, tid, p);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt1);
            store_f32_8_uc(p2_b1, int64_t(lt) * 5120LL, tid, v);
            store_f32_8_uc(local_b0, int64_t(lt) * 5120LL, tid, v);
        }
        xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, seq, 2ULL, static_cast<uint32_t>(nctas), hs);
    }
    if constexpr (TP_SIZE >= 8) {
        for (int lt = t_lo; lt < t_hi; ++lt) {
            float v[8], p[8];
            load_f32_8_glc(local_b0, int64_t(lt) * 5120LL, tid, v);
            load_f32_8_glc(local_b1, int64_t(lt) * 5120LL, tid, p);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt2);
            store_f32_8_uc(p3_b2, int64_t(lt) * 5120LL, tid, v);
            store_f32_8_uc(local_b1, int64_t(lt) * 5120LL, tid, v);
        }
        xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, seq, 3ULL, static_cast<uint32_t>(nctas), hs);
    }

    for (int lt = t_lo; lt < t_hi; ++lt) {
        const int t = tok_off + lt;
        float v[8], p[8];
        if constexpr (TP_SIZE == 2) {
            load_local_8(partial_in, in_is_f32, extra_in_bf16, 1, int64_t(t) * 5120LL, tid, v);
            load_f32_8_glc(local_b0, int64_t(lt) * 5120LL, tid, p);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt1);
        } else if constexpr (TP_SIZE == 4) {
            load_f32_8_glc(local_b0, int64_t(lt) * 5120LL, tid, v);
            load_f32_8_glc(local_b1, int64_t(lt) * 5120LL, tid, p);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt2);
        } else {
            load_f32_8_glc(local_b1, int64_t(lt) * 5120LL, tid, v);
            load_f32_8_glc(local_b2, int64_t(lt) * 5120LL, tid, p);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt3);
        }
        fused_mhc_epilogue_5120(v, t, tid, res_in_4h, post_mix, comb_mix, pre_mix, norm_w,
                                res_out_4h, out_normed, aux_staging, aux_slot, eps, s_sum);
        __syncthreads();
    }

    xgmi_pf_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq, static_cast<uint32_t>(nctas), hs);
}

static inline bool host_valid_peers(const SybilaXgmiPeers* p) {
    if (p == nullptr) return false;
    const int32_t tp = p->tp_size;
    if (tp != 2 && tp != 4 && tp != 8) return false;
    if (p->rank < 0 || p->rank >= 8 || p->peer1 < 0 || p->peer1 >= 8) return false;
    if (tp >= 4 && (p->peer2 < 0 || p->peer2 >= 8)) return false;
    if (tp >= 8 && (p->peer3 < 0 || p->peer3 >= 8)) return false;
    return true;
}

static inline bool host_ring_decode_ok(const SybilaXgmiPeers* p) {
    return host_ring_rows(p) >= 8LL * int64_t(kRingMaxToks);
}

static inline PeerPtrTable8 host_make_peer_table(const SybilaXgmiPeers* p) {
    PeerPtrTable8 tbl{};
    for (int i = 0; i < 8; ++i) {
        tbl.b0[i]    = p->b0[i];
        tbl.flags[i] = p->flags[i];
    }
    return tbl;
}

} // namespace sybila_xgmi

#include "xgmi_rsag_pipelined.cuh"

// ============================================================================
// C ABI Entry Points (include/sybila/ops.h Section A1)
// ============================================================================
namespace sybila::kernels::cdna {

void sybila_xgmi_barrier(const SybilaXgmiPeers* peers, hipStream_t stream) {
    if (!sybila_xgmi::host_valid_peers(peers)) return;
    const int32_t tp = peers->tp_size, r = peers->rank, p1 = peers->peer1;
    const int32_t p2 = (tp >= 4) ? peers->peer2 : r;
    const int32_t p3 = (tp >= 8) ? peers->peer3 : r;
    const int32_t hs = sybila::xgmi_topo_is_host_staged(peers->topo_mode) ? 1 : 0;
    if (tp == 2)      sybila_xgmi::xgmi_barrier_kernel<2><<<1, 64, 0, stream>>>(peers->flags[r], peers->flags[p1], peers->flags[p2], peers->flags[p3], hs);
    else if (tp == 4) sybila_xgmi::xgmi_barrier_kernel<4><<<1, 64, 0, stream>>>(peers->flags[r], peers->flags[p1], peers->flags[p2], peers->flags[p3], hs);
    else              sybila_xgmi::xgmi_barrier_kernel<8><<<1, 64, 0, stream>>>(peers->flags[r], peers->flags[p1], peers->flags[p2], peers->flags[p3], hs);
}

void sybila_xgmi_allreduce(
    const SybilaXgmiPeers* peers,
    const void* partial_in, int32_t in_is_f32,
    const void* extra_bf16, int32_t extra_before_ar,
    void* out_bf16, int32_t num_tokens, int32_t dim,
    uint64_t* seq_counter_dev, hipStream_t stream
) {
    if (num_tokens <= 0 || dim <= 0) return;
    const int32_t tp = (peers != nullptr) ? peers->tp_size : 1;
    const int64_t total_elems = int64_t(num_tokens) * dim;
    if (tp <= 1) {
        sybila_xgmi::allreduce_tp1_generic_kernel<<<dim3(static_cast<unsigned>((total_elems + 255) / 256)), 256, 0, stream>>>(
            partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), static_cast<uint16_t*>(out_bf16), total_elems);
        return;
    }

    if (!sybila_xgmi::host_valid_peers(peers)) return;
    const int32_t r = peers->rank, p1 = peers->peer1;
    const int32_t p2 = (tp >= 4) ? peers->peer2 : r;
    const int32_t p3 = (tp >= 8) ? peers->peer3 : r;
    const uint32_t lt = sybila_xgmi::host_lt_mask(peers);
    const int64_t ring_dim  = sybila_xgmi::host_ring_dim(peers);
    const int64_t ring_rows = sybila_xgmi::host_ring_rows(peers);

    float* lb0 = static_cast<float*>(peers->b0[r]);  float* lb1 = static_cast<float*>(peers->b1[r]);  float* lb2 = static_cast<float*>(peers->b2[r]);
    float* pb0 = static_cast<float*>(peers->b0[p1]); float* pb1 = static_cast<float*>(peers->b1[p2]); float* pb2 = static_cast<float*>(peers->b2[p3]);
    uint64_t* lfl = peers->flags[r], *p1fl = peers->flags[p1], *p2fl = peers->flags[p2], *p3fl = peers->flags[p3];

    const int64_t payload_bytes = total_elems * 2LL;
    const bool aligned_io =
        ((reinterpret_cast<uintptr_t>(partial_in) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_bf16)   & 15u) == 0u) &&
        (extra_bf16 == nullptr || (reinterpret_cast<uintptr_t>(extra_bf16) & 15u) == 0u);
    const bool bf16_h0_base = (in_is_f32 == 0) && (extra_before_ar == 0 || extra_bf16 == nullptr) && aligned_io;
    const bool bf16_h0_ring = bf16_h0_base && ((ring_dim & 3) == 0);

    // 1. Small Decode Latency Path (0-overhead TP=2 Flat Ring + 1-CTA/token Ring for TP=4/8, 0 entry/exit barriers):
    //    - TP=4/8: payload_bytes < 64 KiB -> 1-Shot FullMesh (1 RTT!) / Tree4 (100% 1-hop!) / Butterfly
    //    - TP=2:   payload_bytes < 1 MiB -> 1-RTT Flat Ring (bypasses host_resolve_topo -> ~0 ns host dispatch!)
    const int64_t decode_byte_limit = (tp == 2) ? 1048576LL : 65536LL;

    if (tp == 2 && payload_bytes < decode_byte_limit && aligned_io && sybila_xgmi::host_ring_decode_ok(peers)) {
        if (dim == 768 && num_tokens <= sybila_xgmi::kRingMaxToks && 768 <= ring_dim && ((ring_dim & 3) == 0)) {
            #define L_AR768_2(ST, BH0) sybila_xgmi::xgmi_ar_decode_768_kernel<2, ST, BH0><<<num_tokens, 64, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, ring_dim, \
                partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<uint16_t*>(out_bf16))
            if (num_tokens == 1) { if (bf16_h0_ring) L_AR768_2(true, true);  else L_AR768_2(true, false); }
            else                 { if (bf16_h0_ring) L_AR768_2(false, true); else L_AR768_2(false, false); }
            #undef L_AR768_2
            return;
        }
        // Ultra-low-latency 1-CTA x 256-thr 1-pass TP=2 flat ring (<= 4 KiB, e.g. T=1 H=2048 -> 5.5 us!)
        if ((total_elems & 7LL) == 0LL && (total_elems >> 3) <= 256LL) {
            const int64_t total_u4         = total_elems >> 3;
            const int64_t ring_slot_floats = sybila_xgmi::kRingMaxToks * ring_dim;
            const int64_t need_floats      = bf16_h0_base ? (total_u4 * 4LL) : total_elems;
            if (((ring_slot_floats & 3LL) == 0LL) && need_floats <= ring_slot_floats) {
                if (bf16_h0_base) {
                    sybila_xgmi::xgmi_ar_tp2_flat_ring_reg_kernel<true, 1, true><<<1u, 256, 0, stream>>>(
                        lb0, pb0, lfl, p1fl, seq_counter_dev, lt, ring_slot_floats, total_u4,
                        partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<uint4*>(out_bf16));
                } else {
                    sybila_xgmi::xgmi_ar_tp2_flat_ring_reg_kernel<true, 1, false><<<1u, 256, 0, stream>>>(
                        lb0, pb0, lfl, p1fl, seq_counter_dev, lt, ring_slot_floats, total_u4,
                        partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<uint4*>(out_bf16));
                }
                return;
            }
        }
        // Standard TP=2 decode ring (T <= 64, dim <= 8192): 1-CTA/token with up to 640 thr/CTA, 1 pass, RTT-overlapped unpack & 0 host_resolve_topo!
        if (num_tokens <= sybila_xgmi::kRingMaxToks && dim <= ring_dim && ((ring_dim & 3) == 0) &&
            (dim & 7) == 0 && dim <= 8192) {
            #define L_VEC2(ST, BT, VP, BH0) sybila_xgmi::xgmi_ar_decode_vec_kernel<2, ST, BT, VP, BH0><<<num_tokens, BT, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, dim, ring_dim, \
                partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<uint4*>(out_bf16))
            #define D_VEC2(BT, VP) do { \
                if (num_tokens == 1) { if (bf16_h0_ring) L_VEC2(true, BT, VP, true);  else L_VEC2(true, BT, VP, false); } \
                else                 { if (bf16_h0_ring) L_VEC2(false, BT, VP, true); else L_VEC2(false, BT, VP, false); } \
            } while (0)
            if (dim <= 2048)      D_VEC2(256, 1);
            else if (dim <= 3072) D_VEC2(384, 1);
            else if (dim <= 4096) D_VEC2(512, 1);
            else if (dim <= 5120) D_VEC2(640, 1);
            else                  D_VEC2(512, 2);
            #undef D_VEC2
            #undef L_VEC2
            return;
        }
        // Flat 1-RTT TP=2 ring fallback for irregular shapes (T > 64 or dim > 8192 with payload < 1 MiB)
        if ((total_elems & 7LL) == 0LL) {
            const int64_t total_u4         = total_elems >> 3;
            const int64_t ring_slot_floats = sybila_xgmi::kRingMaxToks * ring_dim;
            const int64_t need_floats      = bf16_h0_base ? (total_u4 * 4LL) : total_elems;
            if (((ring_slot_floats & 3LL) == 0LL) && need_floats <= ring_slot_floats) {
                #define L_TP2_REG(ST, P, BH0, NCTA) sybila_xgmi::xgmi_ar_tp2_flat_ring_reg_kernel<ST, P, BH0><<<NCTA, 256, 0, stream>>>( \
                    lb0, pb0, lfl, p1fl, seq_counter_dev, lt, ring_slot_floats, total_u4, \
                    partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<uint4*>(out_bf16))
                if (total_u4 <= 512LL) {
                    if (bf16_h0_base) L_TP2_REG(true, 2, true, 1u);
                    else              L_TP2_REG(true, 2, false, 1u);
                } else if (bf16_h0_base && total_u4 <= 768LL) {
                    L_TP2_REG(true, 3, true, 1u);
                } else if (bf16_h0_base && total_u4 <= 1024LL) {
                    L_TP2_REG(true, 4, true, 1u);
                } else if (total_u4 <= 6144LL) {
                    const unsigned nctas = static_cast<unsigned>((total_u4 + 511LL) / 512LL);
                    if (bf16_h0_base) L_TP2_REG(false, 2, true, nctas);
                    else              L_TP2_REG(false, 2, false, nctas);
                } else if (bf16_h0_base && total_u4 <= 16384LL) {
                    const unsigned nctas = static_cast<unsigned>((total_u4 + 1023LL) / 1024LL);
                    L_TP2_REG(false, 4, true, nctas);
                } else {
                    if (bf16_h0_base) {
                        sybila_xgmi::xgmi_ar_tp2_flat_ring_stream_kernel<true><<<16u, 256, 0, stream>>>(
                            lb0, pb0, lfl, p1fl, seq_counter_dev, lt, ring_slot_floats, total_u4,
                            partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<uint4*>(out_bf16));
                    } else {
                        sybila_xgmi::xgmi_ar_tp2_flat_ring_stream_kernel<false><<<16u, 256, 0, stream>>>(
                            lb0, pb0, lfl, p1fl, seq_counter_dev, lt, ring_slot_floats, total_u4,
                            partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<uint4*>(out_bf16));
                    }
                }
                #undef L_TP2_REG
                return;
            }
        }
    }

    const auto topo = sybila_xgmi::host_resolve_topo(peers);

    if (payload_bytes < decode_byte_limit && num_tokens <= sybila_xgmi::kRingMaxToks &&
        dim <= ring_dim && ((ring_dim & 3) == 0) && sybila_xgmi::host_ring_decode_ok(peers) && aligned_io) {
        if (dim == 768 && !topo.use_tree4) {
            #define L_AR768(TP, ST, BH0) sybila_xgmi::xgmi_ar_decode_768_kernel<TP, ST, BH0><<<num_tokens, 64, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, ring_dim, \
                partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<uint16_t*>(out_bf16))
            #define D_AR768(TP) do { \
                if (num_tokens == 1) { if (bf16_h0_ring) L_AR768(TP, true, true); else L_AR768(TP, true, false); } \
                else                 { if (bf16_h0_ring) L_AR768(TP, false, true); else L_AR768(TP, false, false); } \
            } while (0)
            if (tp == 2)      D_AR768(2);
            else if (tp == 4) D_AR768(4);
            else              D_AR768(8);
            #undef D_AR768
            #undef L_AR768
            return;
        }
        if ((dim & 7) == 0 && dim <= 8192) {
            // 1a. 1-Shot Direct All-to-All Push (1 RTT!) on FULL_MESH (MI300X / 4-GPU full mesh)
            if (topo.is_full_mesh && ((tp == 4 && num_tokens <= 16) || (tp == 8 && num_tokens <= 8))) {
                const auto tbl = sybila_xgmi::host_make_peer_table(peers);
                #define L_FM(TP, ST, BT, VP, BH0) sybila_xgmi::xgmi_ar_decode_fullmesh_vec_kernel<TP, ST, BT, VP, BH0><<<num_tokens, BT, 0, stream>>>( \
                    tbl, r, seq_counter_dev, dim, ring_dim, \
                    partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<uint4*>(out_bf16))
                #define D_FM_TP(TP, BT, VP) do { \
                    if (num_tokens == 1) { if (bf16_h0_ring) L_FM(TP, true, BT, VP, true); else L_FM(TP, true, BT, VP, false); } \
                    else                 { if (bf16_h0_ring) L_FM(TP, false, BT, VP, true); else L_FM(TP, false, BT, VP, false); } \
                } while (0)
                #define D_FM(BT, VP) do { if (tp == 4) D_FM_TP(4, BT, VP); else D_FM_TP(8, BT, VP); } while (0)
                if (dim <= 2048)      D_FM(256, 1);
                else if (dim <= 3072) D_FM(384, 1);
                else if (dim <= 4096) D_FM(512, 1);
                else if (dim <= 5120) D_FM(640, 1);
                else                  D_FM(512, 2);
                #undef D_FM
                #undef D_FM_TP
                #undef L_FM
                return;
            }
            // 1b. TP=4 Asymmetric Direct-Link Tree (100% 1-hop weight-15 links + BF16_HOP0 for ALL T>=1!)
            if (topo.use_tree4 && dim <= 5120) {
                float* p1b2 = static_cast<float*>(peers->b2[p1]);
                const bool is_hub = topo.is_tree4_hub;
                #define L_T4(ST, BT, HUB, BH0) sybila_xgmi::xgmi_ar_decode_tree4_vec_kernel<ST, BT, HUB, BH0><<<num_tokens, BT, 0, stream>>>( \
                    lb0, lb1, lb2, pb0, pb1, p1b2, lfl, p1fl, p2fl, seq_counter_dev, lt, dim, ring_dim, \
                    partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<uint4*>(out_bf16))
                #define D_T4(BT) do { \
                    if (num_tokens == 1) { \
                        if (bf16_h0_ring) { if (is_hub) L_T4(true, BT, true, true);  else L_T4(true, BT, false, true); } \
                        else              { if (is_hub) L_T4(true, BT, true, false); else L_T4(true, BT, false, false); } \
                    } else { \
                        if (bf16_h0_ring) { if (is_hub) L_T4(false, BT, true, true);  else L_T4(false, BT, false, true); } \
                        else              { if (is_hub) L_T4(false, BT, true, false); else L_T4(false, BT, false, false); } \
                    } \
                } while (0)
                if (dim <= 2048)      D_T4(256);
                else if (dim <= 3072) D_T4(384);
                else if (dim <= 4096) D_T4(512);
                else                  D_T4(640);
                #undef D_T4
                #undef L_T4
                return;
            }
            // 1c. Butterfly Ring Decode (TP=2/4/8, lossless BF16_HOP0 for ALL T>=1!)
            #define L_VEC(TP, ST, BT, VP, BH0) sybila_xgmi::xgmi_ar_decode_vec_kernel<TP, ST, BT, VP, BH0><<<num_tokens, BT, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, dim, ring_dim, \
                partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<uint4*>(out_bf16))
            #define D_VEC_TP(TP, BT, VP) do { \
                if (num_tokens == 1) { if (bf16_h0_ring) L_VEC(TP, true, BT, VP, true); else L_VEC(TP, true, BT, VP, false); } \
                else                 { if (bf16_h0_ring) L_VEC(TP, false, BT, VP, true); else L_VEC(TP, false, BT, VP, false); } \
            } while (0)
            #define D_VEC(BT, VP) do { \
                if (tp == 2)      D_VEC_TP(2, BT, VP); \
                else if (tp == 4) D_VEC_TP(4, BT, VP); \
                else              D_VEC_TP(8, BT, VP); \
            } while (0)
            if (dim <= 2048)      D_VEC(256, 1);
            else if (dim <= 3072) D_VEC(384, 1);
            else if (dim <= 4096) D_VEC(512, 1);
            else if (dim <= 5120) D_VEC(640, 1);
            else                  D_VEC(512, 2);
            #undef D_VEC
            #undef D_VEC_TP
            #undef L_VEC
            return;
        }
    }

    // 2. Medium & Large Bandwidth Path: Persistent Multi-Chunk Reduce-Scatter + All-Gather (RS+AG)
    //    Single kernel launch across ALL chunks, double-buffered ping-pong, 16B float4/uint4 bursts!
    const int64_t buf_bytes  = ring_rows * ring_dim * 4LL;
    const size_t  half_bytes = (buf_bytes > 0) ? ((static_cast<size_t>(buf_bytes) / 2ULL) & ~size_t(255ULL)) : 0ULL;
    int64_t vec_done = 0;

    if (aligned_io && half_bytes >= 4096ULL) {
        if (sybila_xgmi::try_launch_xgmi_ar_rsag_pipelined(
                peers, topo, lt, partial_in, in_is_f32, extra_bf16, extra_before_ar,
                out_bf16, total_elems, half_bytes, bf16_h0_base, vec_done, seq_counter_dev, stream)) {
            // Overlapped multi-buffered pipelined RS+AG launched; any <16/32/64 tail falls through.
        } else if (tp == 4 && topo.use_tree4 && total_elems >= 16) {
            const int64_t vec_total = total_elems & ~15LL;
            const int64_t max_chunk = (bf16_h0_base ? int64_t(half_bytes / 2ULL) : int64_t(half_bytes / 4ULL)) & ~15LL;
            if (vec_total > 0 && max_chunk >= 16) {
                const unsigned grid = sybila_xgmi::host_select_pf_grid(topo, 4, (payload_bytes >= 262144LL) ? 64u : 32u);
                uint8_t* p2b2 = static_cast<uint8_t*>(peers->b2[p2]);
                uint8_t* p1b2 = static_cast<uint8_t*>(peers->b2[p1]);
                #define L_RSAG_T4(HUB, BH0) sybila_xgmi::xgmi_ar_rsag_tree4_kernel<HUB, BH0><<<grid, 256, 0, stream>>>( \
                    static_cast<uint8_t*>(peers->b0[r]), static_cast<uint8_t*>(peers->b1[r]), static_cast<uint8_t*>(peers->b2[r]), \
                    static_cast<uint8_t*>(peers->b0[p1]), static_cast<uint8_t*>(peers->b1[p2]), p2b2, p1b2, \
                    lfl, p1fl, p2fl, seq_counter_dev, lt, \
                    partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, \
                    static_cast<uint4*>(out_bf16), vec_total, max_chunk, half_bytes)
                if (topo.is_tree4_hub) { if (bf16_h0_base) L_RSAG_T4(true, true);  else L_RSAG_T4(true, false); }
                else                   { if (bf16_h0_base) L_RSAG_T4(false, true); else L_RSAG_T4(false, false); }
                #undef L_RSAG_T4
                vec_done = vec_total;
            }
        } else if (topo.cube_coord_ok) {
            if (tp == 2 && total_elems >= 16) {
                const int64_t vec_total = total_elems & ~15LL;
                const int64_t max_chunk = (bf16_h0_base ? int64_t(half_bytes) : int64_t(half_bytes / 2ULL)) & ~15LL;
                if (vec_total > 0 && max_chunk >= 16) {
                    const unsigned grid = sybila_xgmi::host_select_pf_grid(topo, 2, (payload_bytes >= 262144LL) ? 64u : 32u);
                    #define L_RSAG2(BH0) sybila_xgmi::xgmi_ar_rsag_tp2_kernel<BH0><<<grid, 256, 0, stream>>>( \
                        static_cast<uint8_t*>(peers->b0[r]), static_cast<uint8_t*>(peers->b1[r]), \
                        static_cast<uint8_t*>(peers->b0[p1]), static_cast<uint8_t*>(peers->b1[p1]), \
                        lfl, p1fl, seq_counter_dev, lt, topo.cube_coord & 1, \
                        partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, \
                        static_cast<uint4*>(out_bf16), vec_total, max_chunk, half_bytes)
                    if (bf16_h0_base) L_RSAG2(true); else L_RSAG2(false);
                    #undef L_RSAG2
                    vec_done = vec_total;
                }
            } else if (tp == 4 && total_elems >= 32) {
                const int64_t vec_total = total_elems & ~31LL;
                const int64_t max_chunk = (bf16_h0_base ? int64_t(((half_bytes - 256ULL) * 2ULL) / 3ULL)
                                                        : int64_t((half_bytes - 256ULL) / 2ULL)) & ~31LL;
                if (vec_total > 0 && max_chunk >= 32) {
                    const unsigned grid = sybila_xgmi::host_select_pf_grid(topo, 4, (payload_bytes >= 262144LL) ? 64u : 32u);
                    #define L_RSAG4(BH0) sybila_xgmi::xgmi_ar_rsag_tp4_kernel<BH0><<<grid, 256, 0, stream>>>( \
                        static_cast<uint8_t*>(peers->b0[r]), static_cast<uint8_t*>(peers->b1[r]), static_cast<uint8_t*>(peers->b2[r]), \
                        static_cast<uint8_t*>(peers->b0[p1]), static_cast<uint8_t*>(peers->b1[p2]), \
                        static_cast<uint8_t*>(peers->b2[p2]), static_cast<uint8_t*>(peers->b2[p1]), \
                        lfl, p1fl, p2fl, seq_counter_dev, lt, topo.cube_coord, \
                        partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, \
                        static_cast<uint4*>(out_bf16), vec_total, max_chunk, half_bytes)
                    if (bf16_h0_base) L_RSAG4(true); else L_RSAG4(false);
                    #undef L_RSAG4
                    vec_done = vec_total;
                }
            } else if (tp == 8 && total_elems >= 64) {
                const int64_t vec_total = total_elems & ~63LL;
                const int64_t max_chunk = (bf16_h0_base ? int64_t(((half_bytes - 512ULL) * 4ULL) / 7ULL)
                                                        : int64_t((half_bytes - 512ULL) / 2ULL)) & ~63LL;
                if (vec_total > 0 && max_chunk >= 64) {
                    const unsigned grid = sybila_xgmi::host_select_pf_grid(topo, 8, (payload_bytes >= 262144LL) ? 64u : 32u);
                    #define L_RSAG8(BH0) sybila_xgmi::xgmi_ar_rsag_tp8_kernel<BH0><<<grid, 256, 0, stream>>>( \
                        static_cast<uint8_t*>(peers->b0[r]), static_cast<uint8_t*>(peers->b1[r]), static_cast<uint8_t*>(peers->b2[r]), \
                        static_cast<uint8_t*>(peers->b0[p1]), static_cast<uint8_t*>(peers->b1[p2]), \
                        static_cast<uint8_t*>(peers->b2[p3]), static_cast<uint8_t*>(peers->b2[p1]), \
                        lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, topo.cube_coord, \
                        partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, \
                        static_cast<uint4*>(out_bf16), vec_total, max_chunk, half_bytes)
                    if (bf16_h0_base) L_RSAG8(true); else L_RSAG8(false);
                    #undef L_RSAG8
                    vec_done = vec_total;
                }
            }
        }
    }

    if (vec_done >= total_elems) return;

    // 3. Vectorized 16B Prefill / Tail / Unaligned Fallback
    const int64_t max_chunk = ring_rows * ring_dim;
    if (max_chunk <= 0) return;
    const unsigned grid = sybila_xgmi::host_select_pf_grid(topo, tp, (total_elems - vec_done >= 65536LL) ? 64u : 8u);
    const bool pf_bf16_h0 = (in_is_f32 == 0) && (extra_before_ar == 0 || extra_bf16 == nullptr);
    for (int64_t off = vec_done; off < total_elems; off += max_chunk) {
        const int64_t chunk = (total_elems - off < max_chunk) ? (total_elems - off) : max_chunk;
        #define L_PF(TP, BH0) sybila_xgmi::xgmi_ar_prefill_chunked_kernel<TP, BH0><<<grid, 256, 0, stream>>>( \
            lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, \
            partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, \
            static_cast<uint16_t*>(out_bf16), off, chunk)
        if (tp == 2)      { if (pf_bf16_h0) L_PF(2, true); else L_PF(2, false); }
        else if (tp == 4) { if (pf_bf16_h0) L_PF(4, true); else L_PF(4, false); }
        else              { if (pf_bf16_h0) L_PF(8, true); else L_PF(8, false); }
        #undef L_PF
    }
}

void sybila_xgmi_allgather(
    const SybilaXgmiPeers* peers,
    const void* src_bf16,
    void*       dst_bf16,
    int32_t     num_tokens,
    int32_t     cols_per_rank,
    int32_t     gather_dim,
    uint64_t*   seq_counter_dev,
    hipStream_t stream
) {
    if (num_tokens <= 0 || cols_per_rank <= 0) return;
    const int32_t tp = (peers != nullptr) ? peers->tp_size : 1;
    const int64_t total_elems = int64_t(num_tokens) * cols_per_rank;
    if (tp <= 1) {
        if (src_bf16 != dst_bf16) sybila_uva_p2p_copy_bf16(src_bf16, dst_bf16, total_elems, stream);
        return;
    }

    if (!sybila_xgmi::host_valid_peers(peers)) return;
    const int32_t r = peers->rank, p1 = peers->peer1;
    const int32_t p2 = (tp >= 4) ? peers->peer2 : r;
    const int32_t p3 = (tp >= 8) ? peers->peer3 : r;
    const int64_t ring_dim  = sybila_xgmi::host_ring_dim(peers);
    const int64_t ring_rows = sybila_xgmi::host_ring_rows(peers);
    const auto    topo      = sybila_xgmi::host_resolve_topo(peers);
    const int32_t hs        = topo.is_host_staged ? 1 : 0;

    uint16_t* lb0 = static_cast<uint16_t*>(peers->b0[r]);  uint16_t* lb1 = static_cast<uint16_t*>(peers->b1[r]);  uint16_t* lb2 = static_cast<uint16_t*>(peers->b2[r]);
    uint16_t* pb0 = static_cast<uint16_t*>(peers->b0[p1]); uint16_t* pb1 = static_cast<uint16_t*>(peers->b1[p2]); uint16_t* pb2 = static_cast<uint16_t*>(peers->b2[p3]);
    uint64_t* lfl = peers->flags[r], *p1fl = peers->flags[p1], *p2fl = peers->flags[p2], *p3fl = peers->flags[p3];

    // Fastpath: 16B uint4 Vectorized AllGather (0 g/C integer divisions!)
    const bool vec_ok = ((cols_per_rank & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(src_bf16) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(dst_bf16) & 15u) == 0u);
    if (vec_ok) {
        const int32_t C8 = cols_per_rank >> 3;
        const int64_t buf_u4 = (ring_rows * ring_dim) / 4LL;
        const int64_t max_slice_u4 = (tp == 2) ? (buf_u4 - 1LL)
                                   : ((tp == 4) ? ((buf_u4 - 1LL) / 2LL)
                                                : ((buf_u4 - 1LL) / 4LL));
        const int64_t max_toks_chunk = (C8 > 0 && max_slice_u4 > 0) ? (max_slice_u4 / C8) : 0LL;
        if (max_toks_chunk >= 1) {
            const int32_t step_toks = (max_toks_chunk > 0x7FFFFFFFLL) ? 0x7FFFFFFF : int32_t(max_toks_chunk);
            const unsigned grid = sybila_xgmi::host_select_pf_grid(topo, tp, (total_elems >= 65536LL) ? 64u : 16u);
            for (int32_t tok_off = 0; tok_off < num_tokens; tok_off += step_toks) {
                const int32_t chunk_toks = (num_tokens - tok_off < step_toks) ? (num_tokens - tok_off) : step_toks;
                #define L_AG_U4(TP) sybila_xgmi::xgmi_allgather_vec_u4_kernel<TP><<<grid, 256, 0, stream>>>( \
                    lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, r, \
                    static_cast<const uint4*>(src_bf16), static_cast<uint4*>(dst_bf16), \
                    num_tokens, C8, gather_dim, tok_off, chunk_toks, hs)
                if (tp == 2)      L_AG_U4(2);
                else if (tp == 4) L_AG_U4(4);
                else              L_AG_U4(8);
                #undef L_AG_U4
            }
            return;
        }
    }

    // Scalar fallback for odd cols_per_rank or unaligned pointers
    const int64_t max_chunk = (ring_rows * ring_dim) / 2LL - 8LL;
    if (max_chunk <= 0) return;
    const unsigned grid = sybila_xgmi::host_select_pf_grid(topo, tp, (total_elems >= 65536LL) ? 32u : 8u);
    for (int64_t off = 0; off < total_elems; off += max_chunk) {
        const int64_t chunk = (total_elems - off < max_chunk) ? (total_elems - off) : max_chunk;
        #define L_AG(TP) sybila_xgmi::xgmi_allgather_chunked_kernel<TP><<<grid, 256, 0, stream>>>( \
            lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, r, \
            static_cast<const uint16_t*>(src_bf16), static_cast<uint16_t*>(dst_bf16), \
            num_tokens, cols_per_rank, gather_dim, off, chunk, hs)
        if (tp == 2)      L_AG(2);
        else if (tp == 4) L_AG(4);
        else              L_AG(8);
        #undef L_AG
    }
}

void sybila_xgmi_argmax_reduce(
    const SybilaXgmiPeers* peers,
    uint64_t*   local_best_u64,
    int32_t*    out_token_ids,
    int32_t     num_tokens,
    uint64_t*   seq_counter_dev,
    hipStream_t stream
) {
    if (num_tokens <= 0) return;
    const int32_t tp = (peers != nullptr) ? peers->tp_size : 1;
    if (tp <= 1) {
        sybila_xgmi::argmax_tp1_kernel<<<dim3(static_cast<unsigned>((num_tokens + 255) / 256)), 256, 0, stream>>>(
            local_best_u64, out_token_ids, num_tokens);
        return;
    }

    if (!sybila_xgmi::host_valid_peers(peers)) return;
    const int32_t r = peers->rank, p1 = peers->peer1;
    const int32_t p2 = (tp >= 4) ? peers->peer2 : r;
    const int32_t p3 = (tp >= 8) ? peers->peer3 : r;
    const int64_t ring_dim = sybila_xgmi::host_ring_dim(peers);
    const int64_t ring_slot_u64 = (sybila_xgmi::kRingMaxToks * ring_dim) / 2LL;
    const int32_t hs = sybila::xgmi_topo_is_host_staged(peers->topo_mode) ? 1 : 0;

    uint64_t* lb0 = static_cast<uint64_t*>(peers->b0[r]);  uint64_t* lb1 = static_cast<uint64_t*>(peers->b1[r]);  uint64_t* lb2 = static_cast<uint64_t*>(peers->b2[r]);
    uint64_t* pb0 = static_cast<uint64_t*>(peers->b0[p1]); uint64_t* pb1 = static_cast<uint64_t*>(peers->b1[p2]); uint64_t* pb2 = static_cast<uint64_t*>(peers->b2[p3]);
    uint64_t* lfl = peers->flags[r], *p1fl = peers->flags[p1], *p2fl = peers->flags[p2], *p3fl = peers->flags[p3];

    if (num_tokens <= 256 && sybila_xgmi::host_ring_decode_ok(peers) && int64_t(num_tokens) <= ring_slot_u64) {
        if (tp == 2) {
            sybila_xgmi::xgmi_argmax_reduce_small_kernel<2><<<1, 256, 0, stream>>>(
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, ring_slot_u64, local_best_u64, out_token_ids, num_tokens, hs);
            return;
        }
        const auto topo = sybila_xgmi::host_resolve_topo(peers);
        if (topo.use_tree4) {
            uint64_t* p1b2 = static_cast<uint64_t*>(peers->b2[p1]);
            if (topo.is_tree4_hub) {
                sybila_xgmi::xgmi_argmax_reduce_small_tree4_kernel<true><<<1, 256, 0, stream>>>(
                    lb0, lb1, lb2, pb0, pb1, p1b2, lfl, p1fl, p2fl, seq_counter_dev, ring_slot_u64, local_best_u64, out_token_ids, num_tokens);
            } else {
                sybila_xgmi::xgmi_argmax_reduce_small_tree4_kernel<false><<<1, 256, 0, stream>>>(
                    lb0, lb1, lb2, pb0, pb1, p1b2, lfl, p1fl, p2fl, seq_counter_dev, ring_slot_u64, local_best_u64, out_token_ids, num_tokens);
            }
            return;
        }
        if (tp == 4) sybila_xgmi::xgmi_argmax_reduce_small_kernel<4><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, ring_slot_u64, local_best_u64, out_token_ids, num_tokens, hs);
        else         sybila_xgmi::xgmi_argmax_reduce_small_kernel<8><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, ring_slot_u64, local_best_u64, out_token_ids, num_tokens, hs);
    } else {
        const int64_t max_toks = (sybila_xgmi::host_ring_rows(peers) * ring_dim) / 2LL;
        if (max_toks <= 0) return;
        const int32_t step = (max_toks > 0x7FFFFFFFLL) ? 0x7FFFFFFF : int32_t(max_toks);
        for (int32_t off = 0; off < num_tokens; off += step) {
            const int32_t chunk = (num_tokens - off < step) ? (num_tokens - off) : step;
            if (tp == 2)      sybila_xgmi::xgmi_argmax_reduce_large_kernel<2><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, local_best_u64 + off, out_token_ids + off, chunk, hs);
            else if (tp == 4) sybila_xgmi::xgmi_argmax_reduce_large_kernel<4><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, local_best_u64 + off, out_token_ids + off, chunk, hs);
            else              sybila_xgmi::xgmi_argmax_reduce_large_kernel<8><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, local_best_u64 + off, out_token_ids + off, chunk, hs);
        }
    }
}

void sybila_uva_p2p_copy_bf16(const void* src_bf16, void* dst_peer_bf16, int64_t num_elems, hipStream_t stream) {
    if (num_elems <= 0 || src_bf16 == nullptr || dst_peer_bf16 == nullptr) return;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(src_bf16) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(dst_peer_bf16) & 15u) == 0u) &&
                           ((num_elems & 7) == 0);
    if (aligned16) {
        const int64_t n_u4 = num_elems >> 3;
        int64_t blocks = (n_u4 + 255) / 256;
        if (blocks > 65535) blocks = 65535;
        sybila_xgmi::uva_p2p_copy_bf16_u4_kernel<<<dim3(static_cast<unsigned>(blocks)), 256, 0, stream>>>(
            static_cast<const uint4*>(src_bf16), static_cast<uint4*>(dst_peer_bf16), n_u4);
        return;
    }
    int64_t blocks = (num_elems + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    sybila_xgmi::uva_p2p_copy_bf16_scalar_kernel<<<dim3(static_cast<unsigned>(blocks)), 256, 0, stream>>>(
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
    if (num_tokens <= 0 || hidden_size <= 0 || partial_in == nullptr || res_in_bf16 == nullptr || res_out_bf16 == nullptr) return;
    const int32_t tp = (peers != nullptr) ? peers->tp_size : 1;
    const bool do_norm = (norm_w_bf16 != nullptr && normed_out_bf16 != nullptr);
    const bool vec_aligned =
        ((hidden_size & 7) == 0) && (hidden_size <= 8192) &&
        ((reinterpret_cast<uintptr_t>(partial_in)  & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(res_in_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(res_out_bf16)& 15u) == 0u) &&
        (!do_norm || (((reinterpret_cast<uintptr_t>(norm_w_bf16)     & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(normed_out_bf16) & 15u) == 0u))) &&
        (extra_bf16 == nullptr || (reinterpret_cast<uintptr_t>(extra_bf16) & 15u) == 0u);

    auto launch_tp1 = [&](const void* in_ptr, int32_t in_f32, const void* ex_ptr, int32_t ex_bef) {
        const bool va = vec_aligned && ((reinterpret_cast<uintptr_t>(in_ptr) & 15u) == 0u) &&
                        (ex_ptr == nullptr || (reinterpret_cast<uintptr_t>(ex_ptr) & 15u) == 0u);
        if (va) {
            #define L_RN_TP1(BT, VP) sybila_xgmi::ar_res_rmsnorm_tp1_vec_kernel<BT, VP><<<num_tokens, BT, 0, stream>>>( \
                in_ptr, in_f32, static_cast<const uint16_t*>(ex_ptr), ex_bef, \
                static_cast<const uint4*>(res_in_bf16), static_cast<const uint4*>(norm_w_bf16), \
                static_cast<uint4*>(res_out_bf16), static_cast<uint4*>(normed_out_bf16), num_tokens, hidden_size, eps)
            if (hidden_size <= 2048)      L_RN_TP1(256, 1);
            else if (hidden_size <= 3072) L_RN_TP1(384, 1);
            else if (hidden_size <= 4096) L_RN_TP1(512, 1);
            else if (hidden_size <= 5120) L_RN_TP1(640, 1);
            else                          L_RN_TP1(512, 2);
            #undef L_RN_TP1
        } else {
            sybila_xgmi::ar_res_rmsnorm_tp1_generic_kernel<<<num_tokens, 256, 0, stream>>>(
                in_ptr, in_f32, static_cast<const uint16_t*>(ex_ptr), ex_bef,
                static_cast<const uint16_t*>(res_in_bf16), static_cast<const uint16_t*>(norm_w_bf16),
                static_cast<uint16_t*>(res_out_bf16), static_cast<uint16_t*>(normed_out_bf16), num_tokens, hidden_size, eps);
        }
    };

    if (tp <= 1) {
        launch_tp1(partial_in, in_is_f32, extra_bf16, extra_before_ar);
        return;
    }

    if (!sybila_xgmi::host_valid_peers(peers)) return;
    const int32_t r = peers->rank, p1 = peers->peer1;
    const int32_t p2 = (tp >= 4) ? peers->peer2 : r;
    const int32_t p3 = (tp >= 8) ? peers->peer3 : r;
    const uint32_t lt = sybila_xgmi::host_lt_mask(peers);
    const int64_t ring_dim  = sybila_xgmi::host_ring_dim(peers);
    const int64_t ring_rows = sybila_xgmi::host_ring_rows(peers);

    float* lb0 = static_cast<float*>(peers->b0[r]);  float* lb1 = static_cast<float*>(peers->b1[r]);  float* lb2 = static_cast<float*>(peers->b2[r]);
    float* pb0 = static_cast<float*>(peers->b0[p1]); float* pb1 = static_cast<float*>(peers->b1[p2]); float* pb2 = static_cast<float*>(peers->b2[p3]);
    uint64_t* lfl = peers->flags[r], *p1fl = peers->flags[p1], *p2fl = peers->flags[p2], *p3fl = peers->flags[p3];

    const int64_t payload_bytes = int64_t(num_tokens) * hidden_size * 2LL;
    const bool bf16_h0_ring = (in_is_f32 == 0) && (extra_before_ar == 0 || extra_bf16 == nullptr) &&
                              ((ring_dim & 3) == 0) && vec_aligned;

    // 1. Fused 1-CTA/token Ring Decode (ZERO intermediate HBM round-trip + last-hop prefetch of res_in & norm_w!)
    if (num_tokens <= sybila_xgmi::kRingMaxToks && hidden_size <= ring_dim && ((ring_dim & 3) == 0) &&
        sybila_xgmi::host_ring_decode_ok(peers) && vec_aligned) {
        if (tp == 2) {
            // Bypass host_resolve_topo on hot TP=2 decode!
            #define L_RNDEC2(ST, BT, VP, BH0) sybila_xgmi::xgmi_ar_res_rmsnorm_decode_vec_kernel<2, ST, BT, VP, BH0><<<num_tokens, BT, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, hidden_size, ring_dim, \
                partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, \
                static_cast<const uint4*>(res_in_bf16), static_cast<const uint4*>(norm_w_bf16), \
                static_cast<uint4*>(res_out_bf16), static_cast<uint4*>(normed_out_bf16), eps)
            #define D_RNDEC2(BT, VP) do { \
                if (num_tokens == 1) { if (bf16_h0_ring) L_RNDEC2(true, BT, VP, true); else L_RNDEC2(true, BT, VP, false); } \
                else                 { if (bf16_h0_ring) L_RNDEC2(false, BT, VP, true); else L_RNDEC2(false, BT, VP, false); } \
            } while (0)
            if (hidden_size <= 2048)      D_RNDEC2(256, 1);
            else if (hidden_size <= 3072) D_RNDEC2(384, 1);
            else if (hidden_size <= 4096) D_RNDEC2(512, 1);
            else if (hidden_size <= 5120) D_RNDEC2(640, 1);
            else                          D_RNDEC2(512, 2);
            #undef D_RNDEC2
            #undef L_RNDEC2
            return;
        }
        const auto topo = sybila_xgmi::host_resolve_topo(peers);
        if (topo.is_full_mesh && ((tp == 4 && num_tokens <= 16) || (tp == 8 && num_tokens <= 8))) {
            const auto tbl = sybila_xgmi::host_make_peer_table(peers);
            #define L_RNFM(TP, ST, BT, VP, BH0) sybila_xgmi::xgmi_ar_res_rmsnorm_decode_fullmesh_kernel<TP, ST, BT, VP, BH0><<<num_tokens, BT, 0, stream>>>( \
                tbl, r, seq_counter_dev, hidden_size, ring_dim, \
                partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, \
                static_cast<const uint4*>(res_in_bf16), static_cast<const uint4*>(norm_w_bf16), \
                static_cast<uint4*>(res_out_bf16), static_cast<uint4*>(normed_out_bf16), eps)
            #define D_RNFM_TP(TP, BT, VP) do { \
                if (num_tokens == 1) { if (bf16_h0_ring) L_RNFM(TP, true, BT, VP, true); else L_RNFM(TP, true, BT, VP, false); } \
                else                 { if (bf16_h0_ring) L_RNFM(TP, false, BT, VP, true); else L_RNFM(TP, false, BT, VP, false); } \
            } while (0)
            #define D_RNFM(BT, VP) do { if (tp == 4) D_RNFM_TP(4, BT, VP); else D_RNFM_TP(8, BT, VP); } while (0)
            if (hidden_size <= 2048)      D_RNFM(256, 1);
            else if (hidden_size <= 3072) D_RNFM(384, 1);
            else if (hidden_size <= 4096) D_RNFM(512, 1);
            else if (hidden_size <= 5120) D_RNFM(640, 1);
            else                          D_RNFM(512, 2);
            #undef D_RNFM
            #undef D_RNFM_TP
            #undef L_RNFM
            return;
        }
        if (topo.use_tree4) {
            float* p1b2 = static_cast<float*>(peers->b2[p1]);
            const bool is_hub = topo.is_tree4_hub;
            #define L_RNT4(ST, BT, VP, HUB, BH0) sybila_xgmi::xgmi_ar_res_rmsnorm_decode_tree4_kernel<ST, BT, VP, HUB, BH0><<<num_tokens, BT, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, p1b2, lfl, p1fl, p2fl, seq_counter_dev, lt, hidden_size, ring_dim, \
                partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, \
                static_cast<const uint4*>(res_in_bf16), static_cast<const uint4*>(norm_w_bf16), \
                static_cast<uint4*>(res_out_bf16), static_cast<uint4*>(normed_out_bf16), eps)
            #define D_RNT4(BT, VP) do { \
                if (num_tokens == 1) { \
                    if (bf16_h0_ring) { if (is_hub) L_RNT4(true, BT, VP, true, true);  else L_RNT4(true, BT, VP, false, true); } \
                    else              { if (is_hub) L_RNT4(true, BT, VP, true, false); else L_RNT4(true, BT, VP, false, false); } \
                } else { \
                    if (bf16_h0_ring) { if (is_hub) L_RNT4(false, BT, VP, true, true);  else L_RNT4(false, BT, VP, false, true); } \
                    else              { if (is_hub) L_RNT4(false, BT, VP, true, false); else L_RNT4(false, BT, VP, false, false); } \
                } \
            } while (0)
            if (hidden_size <= 2048)      D_RNT4(256, 1);
            else if (hidden_size <= 3072) D_RNT4(384, 1);
            else if (hidden_size <= 4096) D_RNT4(512, 1);
            else if (hidden_size <= 5120) D_RNT4(640, 1);
            else                          D_RNT4(512, 2);
            #undef D_RNT4
            #undef L_RNT4
            return;
        }
        #define L_RNDEC(TP, ST, BT, VP, BH0) sybila_xgmi::xgmi_ar_res_rmsnorm_decode_vec_kernel<TP, ST, BT, VP, BH0><<<num_tokens, BT, 0, stream>>>( \
            lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, hidden_size, ring_dim, \
            partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, \
            static_cast<const uint4*>(res_in_bf16), static_cast<const uint4*>(norm_w_bf16), \
            static_cast<uint4*>(res_out_bf16), static_cast<uint4*>(normed_out_bf16), eps)
        #define D_RNDEC_TP(TP, BT, VP) do { \
            if (num_tokens == 1) { if (bf16_h0_ring) L_RNDEC(TP, true, BT, VP, true); else L_RNDEC(TP, true, BT, VP, false); } \
            else                 { if (bf16_h0_ring) L_RNDEC(TP, false, BT, VP, true); else L_RNDEC(TP, false, BT, VP, false); } \
        } while (0)
        #define D_RNDEC(BT, VP) do { \
            if (tp == 4) D_RNDEC_TP(4, BT, VP); \
            else         D_RNDEC_TP(8, BT, VP); \
        } while (0)
        if (hidden_size <= 2048)      D_RNDEC(256, 1);
        else if (hidden_size <= 3072) D_RNDEC(384, 1);
        else if (hidden_size <= 4096) D_RNDEC(512, 1);
        else if (hidden_size <= 5120) D_RNDEC(640, 1);
        else                          D_RNDEC(512, 2);
        #undef D_RNDEC
        #undef D_RNDEC_TP
        #undef L_RNDEC
        return;
    }

    // 2. Large Prefill Bandwidth Path (>= 512 KiB with distinct normed_out scratch):
    //    Use Persistent Multi-Chunk RS+AG (2x-3.56x less xGMI traffic!) + 1-pass TP1 Residual+RMSNorm!
    if (do_norm && payload_bytes >= 524288LL &&
        normed_out_bf16 != res_in_bf16 && normed_out_bf16 != res_out_bf16 &&
        normed_out_bf16 != partial_in  && normed_out_bf16 != extra_bf16) {
        cdna::sybila_xgmi_allreduce(peers, partial_in, in_is_f32, extra_bf16, extra_before_ar,
                                    normed_out_bf16, num_tokens, hidden_size, seq_counter_dev, stream);
        launch_tp1(normed_out_bf16, 0, nullptr, 0);
        return;
    }

    // 3. Fused Chunked Prefill / Aliased / Arbitrary-H Fallback
    const auto topo = sybila_xgmi::host_resolve_topo(peers);
    const int64_t max_toks_chunk = (ring_rows * ring_dim) / int64_t(hidden_size);
    if (max_toks_chunk <= 0) return;
    const int32_t step_toks = (max_toks_chunk > 0x7FFFFFFFLL) ? 0x7FFFFFFF : int32_t(max_toks_chunk);
    const unsigned grid = sybila_xgmi::host_select_pf_grid(topo, tp, (num_tokens >= 64) ? 64u : 8u);
    const bool pf_bf16_h0 = (in_is_f32 == 0) && (extra_before_ar == 0 || extra_bf16 == nullptr);
    for (int32_t off = 0; off < num_tokens; off += step_toks) {
        const int32_t chunk = (num_tokens - off < step_toks) ? (num_tokens - off) : step_toks;
        #define L_RNPF(TP, BH0) sybila_xgmi::xgmi_ar_res_rmsnorm_prefill_kernel<TP, BH0><<<grid, 256, 0, stream>>>( \
            lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, \
            partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, \
            static_cast<const uint16_t*>(res_in_bf16), static_cast<const uint16_t*>(norm_w_bf16), \
            static_cast<uint16_t*>(res_out_bf16), static_cast<uint16_t*>(normed_out_bf16), \
            off, chunk, hidden_size, eps)
        if (tp == 2)      { if (pf_bf16_h0) L_RNPF(2, true); else L_RNPF(2, false); }
        else if (tp == 4) { if (pf_bf16_h0) L_RNPF(4, true); else L_RNPF(4, false); }
        else              { if (pf_bf16_h0) L_RNPF(8, true); else L_RNPF(8, false); }
        #undef L_RNPF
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
    if (num_tokens <= 0 || hidden_size <= 0) return;
    const int32_t tp = (peers != nullptr) ? peers->tp_size : 1;
    const bool has_lat = (latent_partial_f32 != nullptr && latent_dim == 768);

    // Fastpath: hidden_size == 3072 (NemoChonk 3-stream WideRes AND #173 single-stream MTP!)
    if (hidden_size == 3072) {
        if (tp <= 1) {
            if (has_lat) {
                sybila_xgmi::wide_tp1_fused_3072_kernel<true><<<num_tokens, 448, 0, stream>>>(
                    partial_in, in_is_f32, static_cast<const uint16_t*>(extra_update_bf16), extra_before_ar,
                    latent_partial_f32, static_cast<const uint16_t*>(latent_norm_w_bf16), static_cast<uint16_t*>(latent_norm_out_bf16),
                    static_cast<const uint4*>(streams_in_bf16), static_cast<const uint16_t*>(write_logit_bf16),
                    static_cast<const uint16_t*>(retention_logit_bf16), static_cast<uint4*>(streams_out_bf16),
                    static_cast<const uint16_t*>(next_read_logit1), static_cast<const uint4*>(next_norm_w1), static_cast<uint4*>(next_out1_bf16),
                    static_cast<const uint16_t*>(next_read_logit2), static_cast<const uint4*>(next_norm_w2), static_cast<uint4*>(next_out2_bf16),
                    num_tokens, max_forget, eps);
            } else {
                sybila_xgmi::wide_tp1_fused_3072_kernel<false><<<num_tokens, 384, 0, stream>>>(
                    partial_in, in_is_f32, static_cast<const uint16_t*>(extra_update_bf16), extra_before_ar,
                    nullptr, nullptr, nullptr,
                    static_cast<const uint4*>(streams_in_bf16), static_cast<const uint16_t*>(write_logit_bf16),
                    static_cast<const uint16_t*>(retention_logit_bf16), static_cast<uint4*>(streams_out_bf16),
                    static_cast<const uint16_t*>(next_read_logit1), static_cast<const uint4*>(next_norm_w1), static_cast<uint4*>(next_out1_bf16),
                    static_cast<const uint16_t*>(next_read_logit2), static_cast<const uint4*>(next_norm_w2), static_cast<uint4*>(next_out2_bf16),
                    num_tokens, max_forget, eps);
            }
            return;
        }

        if (!sybila_xgmi::host_valid_peers(peers)) return;
        const int32_t r = peers->rank, p1 = peers->peer1;
        const int32_t p2 = (tp >= 4) ? peers->peer2 : r;
        const int32_t p3 = (tp >= 8) ? peers->peer3 : r;
        const uint32_t lt = sybila_xgmi::host_lt_mask(peers);
        const int64_t ring_dim = sybila_xgmi::host_ring_dim(peers);

        float* lb0 = static_cast<float*>(peers->b0[r]);  float* lb1 = static_cast<float*>(peers->b1[r]);  float* lb2 = static_cast<float*>(peers->b2[r]);
        float* pb0 = static_cast<float*>(peers->b0[p1]); float* pb1 = static_cast<float*>(peers->b1[p2]); float* pb2 = static_cast<float*>(peers->b2[p3]);
        uint64_t* lfl = peers->flags[r], *p1fl = peers->flags[p1], *p2fl = peers->flags[p2], *p3fl = peers->flags[p3];

        const int64_t need_dim = has_lat ? 3840LL : 3072LL;
        const bool bf16_h0_pf  = (in_is_f32 == 0) && (extra_before_ar == 0 || extra_update_bf16 == nullptr) &&
                                 ((reinterpret_cast<uintptr_t>(partial_in) & 15u) == 0u);
        const bool bf16_h0     = bf16_h0_pf && ((ring_dim & 3) == 0);
        const bool ring_ok     = (need_dim <= ring_dim) && sybila_xgmi::host_ring_decode_ok(peers);

        // 0-overhead TP=2 Decode Fastpath (bypasses host_resolve_topo completely!)
        if (tp == 2 && num_tokens <= sybila_xgmi::kRingMaxToks && ring_ok) {
            #define L_WDEC2(ST, HL, BH0) sybila_xgmi::xgmi_ar_wide_decode_3072_kernel<2, ST, HL, BH0><<<num_tokens, (HL) ? 448 : 384, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, ring_dim, \
                partial_in, in_is_f32, static_cast<const uint16_t*>(extra_update_bf16), extra_before_ar, \
                latent_partial_f32, static_cast<const uint16_t*>(latent_norm_w_bf16), static_cast<uint16_t*>(latent_norm_out_bf16), \
                static_cast<const uint4*>(streams_in_bf16), static_cast<const uint16_t*>(write_logit_bf16), \
                static_cast<const uint16_t*>(retention_logit_bf16), static_cast<uint4*>(streams_out_bf16), \
                static_cast<const uint16_t*>(next_read_logit1), static_cast<const uint4*>(next_norm_w1), static_cast<uint4*>(next_out1_bf16), \
                static_cast<const uint16_t*>(next_read_logit2), static_cast<const uint4*>(next_norm_w2), static_cast<uint4*>(next_out2_bf16), \
                max_forget, eps)
            #define D_WDEC2_BH0(ST, HL) do { if (bf16_h0) L_WDEC2(ST, HL, true); else L_WDEC2(ST, HL, false); } while (0)
            if (num_tokens == 1) { if (has_lat) D_WDEC2_BH0(true, true);  else D_WDEC2_BH0(true, false); }
            else                 { if (has_lat) D_WDEC2_BH0(false, true); else D_WDEC2_BH0(false, false); }
            #undef D_WDEC2_BH0
            #undef L_WDEC2
            return;
        }

        const auto topo = sybila_xgmi::host_resolve_topo(peers);

        // 1. Decode Ring Paths: FullMesh (1 RTT!) / Tree4 (100% 1-hop!) / Butterfly (T < 64 for TP=4/8 RS+AG)
        if (ring_ok && num_tokens <= sybila_xgmi::kRingMaxToks) {
            if (topo.is_full_mesh && ((tp == 4 && num_tokens <= 16) || (tp == 8 && num_tokens <= 8))) {
                const auto tbl = sybila_xgmi::host_make_peer_table(peers);
                #define L_WFM(TP, ST, HL, BH0) sybila_xgmi::xgmi_ar_wide_decode_fullmesh_3072_kernel<TP, ST, HL, BH0><<<num_tokens, (HL) ? 448 : 384, 0, stream>>>( \
                    tbl, r, seq_counter_dev, ring_dim, \
                    partial_in, in_is_f32, static_cast<const uint16_t*>(extra_update_bf16), extra_before_ar, \
                    latent_partial_f32, static_cast<const uint16_t*>(latent_norm_w_bf16), static_cast<uint16_t*>(latent_norm_out_bf16), \
                    static_cast<const uint4*>(streams_in_bf16), static_cast<const uint16_t*>(write_logit_bf16), \
                    static_cast<const uint16_t*>(retention_logit_bf16), static_cast<uint4*>(streams_out_bf16), \
                    static_cast<const uint16_t*>(next_read_logit1), static_cast<const uint4*>(next_norm_w1), static_cast<uint4*>(next_out1_bf16), \
                    static_cast<const uint16_t*>(next_read_logit2), static_cast<const uint4*>(next_norm_w2), static_cast<uint4*>(next_out2_bf16), \
                    max_forget, eps)
                #define D_WFM_BH0(TP, ST, HL) do { if (bf16_h0) L_WFM(TP, ST, HL, true); else L_WFM(TP, ST, HL, false); } while (0)
                #define D_WFM(TP) do { \
                    if (num_tokens == 1) { if (has_lat) D_WFM_BH0(TP, true, true);  else D_WFM_BH0(TP, true, false); } \
                    else                 { if (has_lat) D_WFM_BH0(TP, false, true); else D_WFM_BH0(TP, false, false); } \
                } while (0)
                if (tp == 4) D_WFM(4); else D_WFM(8);
                #undef D_WFM
                #undef D_WFM_BH0
                #undef L_WFM
                return;
            }
            if (topo.use_tree4) {
                float* p1b2 = static_cast<float*>(peers->b2[p1]);
                const bool is_hub = topo.is_tree4_hub;
                #define L_WT4(ST, HL, HUB, BH0) sybila_xgmi::xgmi_ar_wide_decode_tree4_3072_kernel<ST, HL, HUB, BH0><<<num_tokens, (HL) ? 448 : 384, 0, stream>>>( \
                    lb0, lb1, lb2, pb0, pb1, p1b2, lfl, p1fl, p2fl, seq_counter_dev, lt, ring_dim, \
                    partial_in, in_is_f32, static_cast<const uint16_t*>(extra_update_bf16), extra_before_ar, \
                    latent_partial_f32, static_cast<const uint16_t*>(latent_norm_w_bf16), static_cast<uint16_t*>(latent_norm_out_bf16), \
                    static_cast<const uint4*>(streams_in_bf16), static_cast<const uint16_t*>(write_logit_bf16), \
                    static_cast<const uint16_t*>(retention_logit_bf16), static_cast<uint4*>(streams_out_bf16), \
                    static_cast<const uint16_t*>(next_read_logit1), static_cast<const uint4*>(next_norm_w1), static_cast<uint4*>(next_out1_bf16), \
                    static_cast<const uint16_t*>(next_read_logit2), static_cast<const uint4*>(next_norm_w2), static_cast<uint4*>(next_out2_bf16), \
                    max_forget, eps)
                #define D_WT4(ST, HL) do { \
                    if (bf16_h0) { if (is_hub) L_WT4(ST, HL, true, true);  else L_WT4(ST, HL, false, true); } \
                    else         { if (is_hub) L_WT4(ST, HL, true, false); else L_WT4(ST, HL, false, false); } \
                } while (0)
                if (num_tokens == 1) { if (has_lat) D_WT4(true, true);  else D_WT4(true, false); }
                else                 { if (has_lat) D_WT4(false, true); else D_WT4(false, false); }
                #undef D_WT4
                #undef L_WT4
                return;
            }
            if (!(topo.cube_coord_ok && (tp == 4 || tp == 8) && num_tokens >= 64)) {
                #define L_WDEC(TP, ST, HL, BH0) sybila_xgmi::xgmi_ar_wide_decode_3072_kernel<TP, ST, HL, BH0><<<num_tokens, (HL) ? 448 : 384, 0, stream>>>( \
                    lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, ring_dim, \
                    partial_in, in_is_f32, static_cast<const uint16_t*>(extra_update_bf16), extra_before_ar, \
                    latent_partial_f32, static_cast<const uint16_t*>(latent_norm_w_bf16), static_cast<uint16_t*>(latent_norm_out_bf16), \
                    static_cast<const uint4*>(streams_in_bf16), static_cast<const uint16_t*>(write_logit_bf16), \
                    static_cast<const uint16_t*>(retention_logit_bf16), static_cast<uint4*>(streams_out_bf16), \
                    static_cast<const uint16_t*>(next_read_logit1), static_cast<const uint4*>(next_norm_w1), static_cast<uint4*>(next_out1_bf16), \
                    static_cast<const uint16_t*>(next_read_logit2), static_cast<const uint4*>(next_norm_w2), static_cast<uint4*>(next_out2_bf16), \
                    max_forget, eps)
                #define D_WDEC_BH0(TP, ST, HL) do { if (bf16_h0) L_WDEC(TP, ST, HL, true); else L_WDEC(TP, ST, HL, false); } while (0)
                #define D_WDEC(TP) do { \
                    if (num_tokens == 1) { if (has_lat) D_WDEC_BH0(TP, true, true);  else D_WDEC_BH0(TP, true, false); } \
                    else                 { if (has_lat) D_WDEC_BH0(TP, false, true); else D_WDEC_BH0(TP, false, false); } \
                } while (0)
                if (tp == 2)      D_WDEC(2);
                else if (tp == 4) D_WDEC(4);
                else              D_WDEC(8);
                #undef D_WDEC
                #undef D_WDEC_BH0
                #undef L_WDEC
                return;
            }
        }

        // 2. Prefill Wide AR: Tree4 / Token-Partitioned FP32-Exact RS+AG (TP=4/8, T>=64) / Chunked 16B BF16_HOP0!
        const int64_t max_toks_chunk = (sybila_xgmi::host_ring_rows(peers) * ring_dim) / need_dim;
        if (max_toks_chunk <= 0) return;
        const int32_t step_toks = (max_toks_chunk > 0x7FFFFFFFLL) ? 0x7FFFFFFF : int32_t(max_toks_chunk);
        const unsigned grid = sybila_xgmi::host_select_pf_grid(topo, tp, (num_tokens >= 64) ? 64u : 8u);

        auto launch_wide_pf_chunk = [&](int32_t off, int32_t chunk) {
            const unsigned g = sybila_xgmi::host_select_pf_grid(topo, tp, (chunk >= 64) ? 64u : 8u);
            #define L_WPF(TP, HL, BH0) sybila_xgmi::xgmi_ar_wide_prefill_3072_kernel<TP, HL, BH0><<<g, (HL) ? 448 : 384, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, \
                partial_in, in_is_f32, static_cast<const uint16_t*>(extra_update_bf16), extra_before_ar, \
                latent_partial_f32, static_cast<const uint16_t*>(latent_norm_w_bf16), static_cast<uint16_t*>(latent_norm_out_bf16), \
                static_cast<const uint4*>(streams_in_bf16), static_cast<const uint16_t*>(write_logit_bf16), \
                static_cast<const uint16_t*>(retention_logit_bf16), static_cast<uint4*>(streams_out_bf16), \
                static_cast<const uint16_t*>(next_read_logit1), static_cast<const uint4*>(next_norm_w1), static_cast<uint4*>(next_out1_bf16), \
                static_cast<const uint16_t*>(next_read_logit2), static_cast<const uint4*>(next_norm_w2), static_cast<uint4*>(next_out2_bf16), \
                off, chunk, max_forget, eps)
            #define D_WPF(TP) do { \
                if (has_lat) { if (bf16_h0_pf) L_WPF(TP, true, true);  else L_WPF(TP, true, false); } \
                else         { if (bf16_h0_pf) L_WPF(TP, false, true); else L_WPF(TP, false, false); } \
            } while (0)
            if (tp == 2)      D_WPF(2);
            else if (tp == 4) D_WPF(4);
            else              D_WPF(8);
            #undef D_WPF
            #undef L_WPF
        };

        if (topo.use_tree4) {
            float* p1b2 = static_cast<float*>(peers->b2[p1]);
            const bool is_hub = topo.is_tree4_hub;
            for (int32_t off = 0; off < num_tokens; off += step_toks) {
                const int32_t chunk = (num_tokens - off < step_toks) ? (num_tokens - off) : step_toks;
                #define L_WPF_T4(HL, HUB, BH0) sybila_xgmi::xgmi_ar_wide_prefill_tree4_3072_kernel<HL, HUB, BH0><<<grid, (HL) ? 448 : 384, 0, stream>>>( \
                    lb0, lb1, lb2, pb0, pb1, p1b2, lfl, p1fl, p2fl, seq_counter_dev, lt, \
                    partial_in, in_is_f32, static_cast<const uint16_t*>(extra_update_bf16), extra_before_ar, \
                    latent_partial_f32, static_cast<const uint16_t*>(latent_norm_w_bf16), static_cast<uint16_t*>(latent_norm_out_bf16), \
                    static_cast<const uint4*>(streams_in_bf16), static_cast<const uint16_t*>(write_logit_bf16), \
                    static_cast<const uint16_t*>(retention_logit_bf16), static_cast<uint4*>(streams_out_bf16), \
                    static_cast<const uint16_t*>(next_read_logit1), static_cast<const uint4*>(next_norm_w1), static_cast<uint4*>(next_out1_bf16), \
                    static_cast<const uint16_t*>(next_read_logit2), static_cast<const uint4*>(next_norm_w2), static_cast<uint4*>(next_out2_bf16), \
                    off, chunk, max_forget, eps)
                #define D_WPF_T4(HL) do { \
                    if (bf16_h0_pf) { if (is_hub) L_WPF_T4(HL, true, true);  else L_WPF_T4(HL, false, true); } \
                    else            { if (is_hub) L_WPF_T4(HL, true, false); else L_WPF_T4(HL, false, false); } \
                } while (0)
                if (has_lat) D_WPF_T4(true); else D_WPF_T4(false);
                #undef D_WPF_T4
                #undef L_WPF_T4
            }
            return;
        }

        if (topo.cube_coord_ok && (tp == 4 || tp == 8) && num_tokens >= tp) {
            const int64_t rsag_step64 = (tp == 4) ? ((max_toks_chunk / 4LL) * 4LL)
                                                  : ((max_toks_chunk / 6LL) * 8LL);
            if (rsag_step64 >= tp) {
                const int32_t rsag_step = (rsag_step64 > 0x7FFFFFF0LL) ? 0x7FFFFFF0 : int32_t(rsag_step64);
                const int32_t main_toks = (num_tokens / tp) * tp;
                float* p1b2 = static_cast<float*>(peers->b2[p1]);
                for (int32_t off = 0; off < main_toks; off += rsag_step) {
                    const int32_t chunk = (main_toks - off < rsag_step) ? (main_toks - off) : rsag_step;
                    if (tp == 4) {
                        float* p2b2 = static_cast<float*>(peers->b2[p2]);
                        #define L_WRS4(HL, BH0) sybila_xgmi::xgmi_ar_wide_prefill_rsag_tp4_3072_kernel<HL, BH0><<<grid, (HL) ? 448 : 384, 0, stream>>>( \
                            lb0, lb1, lb2, pb0, pb1, p2b2, p1b2, lfl, p1fl, p2fl, seq_counter_dev, lt, topo.cube_coord, \
                            partial_in, in_is_f32, static_cast<const uint16_t*>(extra_update_bf16), extra_before_ar, \
                            latent_partial_f32, static_cast<const uint16_t*>(latent_norm_w_bf16), static_cast<uint16_t*>(latent_norm_out_bf16), \
                            static_cast<const uint4*>(streams_in_bf16), static_cast<const uint16_t*>(write_logit_bf16), \
                            static_cast<const uint16_t*>(retention_logit_bf16), static_cast<uint4*>(streams_out_bf16), \
                            static_cast<const uint16_t*>(next_read_logit1), static_cast<const uint4*>(next_norm_w1), static_cast<uint4*>(next_out1_bf16), \
                            static_cast<const uint16_t*>(next_read_logit2), static_cast<const uint4*>(next_norm_w2), static_cast<uint4*>(next_out2_bf16), \
                            off, chunk, max_forget, eps)
                        if (has_lat) { if (bf16_h0_pf) L_WRS4(true, true);  else L_WRS4(true, false); }
                        else         { if (bf16_h0_pf) L_WRS4(false, true); else L_WRS4(false, false); }
                        #undef L_WRS4
                    } else {
                        #define L_WRS8(HL, BH0) sybila_xgmi::xgmi_ar_wide_prefill_rsag_tp8_3072_kernel<HL, BH0><<<grid, (HL) ? 448 : 384, 0, stream>>>( \
                            lb0, lb1, lb2, pb0, pb1, pb2, p1b2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, topo.cube_coord, \
                            partial_in, in_is_f32, static_cast<const uint16_t*>(extra_update_bf16), extra_before_ar, \
                            latent_partial_f32, static_cast<const uint16_t*>(latent_norm_w_bf16), static_cast<uint16_t*>(latent_norm_out_bf16), \
                            static_cast<const uint4*>(streams_in_bf16), static_cast<const uint16_t*>(write_logit_bf16), \
                            static_cast<const uint16_t*>(retention_logit_bf16), static_cast<uint4*>(streams_out_bf16), \
                            static_cast<const uint16_t*>(next_read_logit1), static_cast<const uint4*>(next_norm_w1), static_cast<uint4*>(next_out1_bf16), \
                            static_cast<const uint16_t*>(next_read_logit2), static_cast<const uint4*>(next_norm_w2), static_cast<uint4*>(next_out2_bf16), \
                            off, chunk, max_forget, eps)
                        if (has_lat) { if (bf16_h0_pf) L_WRS8(true, true);  else L_WRS8(true, false); }
                        else         { if (bf16_h0_pf) L_WRS8(false, true); else L_WRS8(false, false); }
                        #undef L_WRS8
                    }
                }
                if (main_toks < num_tokens) {
                    launch_wide_pf_chunk(main_toks, num_tokens - main_toks);
                }
                return;
            }
        }

        for (int32_t off = 0; off < num_tokens; off += step_toks) {
            const int32_t chunk = (num_tokens - off < step_toks) ? (num_tokens - off) : step_toks;
            launch_wide_pf_chunk(off, chunk);
        }
        return;
    }

    // Generic fallback for any hidden_size != 3072 (calls unfused primitives!)
    if (latent_partial_f32 != nullptr && latent_dim > 0 && latent_norm_out_bf16 != nullptr) {
        cdna::sybila_xgmi_allreduce(peers, latent_partial_f32, 1, nullptr, 0, latent_norm_out_bf16, num_tokens, latent_dim, seq_counter_dev, stream);
        if (latent_norm_w_bf16 != nullptr) {
            sybila_rmsnorm_bf16(latent_norm_out_bf16, latent_norm_w_bf16, latent_norm_out_bf16, num_tokens, latent_dim, eps, stream);
        }
    }
    const bool single_stream = (write_logit_bf16 == nullptr && retention_logit_bf16 == nullptr);
    if (single_stream) {
        void* tmp = (next_out1_bf16 != nullptr && next_out1_bf16 != streams_in_bf16)
            ? next_out1_bf16
            : ((next_out2_bf16 != nullptr && next_out2_bf16 != streams_in_bf16)
                ? next_out2_bf16
                : ((streams_out_bf16 != streams_in_bf16) ? streams_out_bf16 : nullptr));
        if (tmp != nullptr) {
            cdna::sybila_xgmi_allreduce(peers, partial_in, in_is_f32, extra_update_bf16, extra_before_ar, tmp, num_tokens, hidden_size, seq_counter_dev, stream);
            sybila_residual_add_rmsnorm_bf16(tmp, nullptr, streams_in_bf16, next_norm_w1, streams_out_bf16, next_out1_bf16, num_tokens, hidden_size, eps, stream);
            if (next_norm_w2 != nullptr && next_out2_bf16 != nullptr) {
                sybila_rmsnorm_bf16(streams_out_bf16, next_norm_w2, next_out2_bf16, num_tokens, hidden_size, eps, stream);
            }
        }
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
    if (num_tokens <= 0 || hidden_size <= 0) return;
    const int32_t tp = (peers != nullptr) ? peers->tp_size : 1;

    if (tp <= 1) {
        if (hidden_size == 2048) {
            sybila_xgmi::hc_tp1_2048_kernel<<<num_tokens, 256, 0, stream>>>(
                partial_in, in_is_f32, shared_in_bf16, static_cast<uint16_t*>(y_out_bf16),
                static_cast<const uint16_t*>(h_in_bf16), inj_w_f32,
                static_cast<uint16_t*>(h_out_bf16), static_cast<const uint16_t*>(next_hc_norm_w),
                static_cast<uint16_t*>(h_norm_out_bf16), num_tokens, eps);
        } else {
            sybila_xgmi::hc_tp1_generic_kernel<<<num_tokens, 256, 0, stream>>>(
                partial_in, in_is_f32, shared_in_bf16, static_cast<uint16_t*>(y_out_bf16),
                static_cast<const uint16_t*>(h_in_bf16), inj_w_f32,
                static_cast<uint16_t*>(h_out_bf16), static_cast<const uint16_t*>(next_hc_norm_w),
                static_cast<uint16_t*>(h_norm_out_bf16), num_tokens, hidden_size, eps);
        }
        return;
    }

    if (!sybila_xgmi::host_valid_peers(peers)) return;
    const int32_t r = peers->rank, p1 = peers->peer1;
    const int32_t p2 = (tp >= 4) ? peers->peer2 : r;
    const int32_t p3 = (tp >= 8) ? peers->peer3 : r;
    const uint32_t lt = sybila_xgmi::host_lt_mask(peers);
    const int64_t ring_dim = sybila_xgmi::host_ring_dim(peers);

    float* lb0 = static_cast<float*>(peers->b0[r]);  float* lb1 = static_cast<float*>(peers->b1[r]);  float* lb2 = static_cast<float*>(peers->b2[r]);
    float* pb0 = static_cast<float*>(peers->b0[p1]); float* pb1 = static_cast<float*>(peers->b1[p2]); float* pb2 = static_cast<float*>(peers->b2[p3]);
    uint64_t* lfl = peers->flags[r], *p1fl = peers->flags[p1], *p2fl = peers->flags[p2], *p3fl = peers->flags[p3];

    if (hidden_size == 2048) {
        const bool bf16_h0_pf = (in_is_f32 == 0) && (shared_in_bf16 == nullptr) &&
                                ((reinterpret_cast<uintptr_t>(partial_in) & 15u) == 0u);
        const bool bf16_h0    = bf16_h0_pf && ((ring_dim & 3) == 0);
        const bool ring_ok    = (2048 <= ring_dim) && sybila_xgmi::host_ring_decode_ok(peers);

        // 0-overhead TP=2 Decode Fastpath (bypasses host_resolve_topo completely!)
        if (tp == 2 && num_tokens <= sybila_xgmi::kRingMaxToks && ring_ok) {
            #define L_HC_DEC2(ST, BH0) sybila_xgmi::xgmi_ar_hc_decode_2048_kernel<2, ST, BH0><<<num_tokens, 256, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, ring_dim, \
                partial_in, in_is_f32, shared_in_bf16, static_cast<uint16_t*>(y_out_bf16), \
                static_cast<const uint16_t*>(h_in_bf16), inj_w_f32, static_cast<uint16_t*>(h_out_bf16), \
                static_cast<const uint16_t*>(next_hc_norm_w), static_cast<uint16_t*>(h_norm_out_bf16), eps)
            if (num_tokens == 1) { if (bf16_h0) L_HC_DEC2(true, true);  else L_HC_DEC2(true, false); }
            else                 { if (bf16_h0) L_HC_DEC2(false, true); else L_HC_DEC2(false, false); }
            #undef L_HC_DEC2
            return;
        }

        const auto topo = sybila_xgmi::host_resolve_topo(peers);

        // 1. Decode Ring Paths: FullMesh (1 RTT!) / Tree4 (100% 1-hop!) / Butterfly (T < 64 for TP=4/8 RS+AG)
        if (ring_ok && num_tokens <= sybila_xgmi::kRingMaxToks) {
            if (topo.is_full_mesh && ((tp == 4 && num_tokens <= 16) || (tp == 8 && num_tokens <= 8))) {
                const auto tbl = sybila_xgmi::host_make_peer_table(peers);
                #define L_HC_FM(TP, ST, BH0) sybila_xgmi::xgmi_ar_hc_decode_fullmesh_2048_kernel<TP, ST, BH0><<<num_tokens, 256, 0, stream>>>( \
                    tbl, r, seq_counter_dev, ring_dim, \
                    partial_in, in_is_f32, shared_in_bf16, static_cast<uint16_t*>(y_out_bf16), \
                    static_cast<const uint16_t*>(h_in_bf16), inj_w_f32, static_cast<uint16_t*>(h_out_bf16), \
                    static_cast<const uint16_t*>(next_hc_norm_w), static_cast<uint16_t*>(h_norm_out_bf16), eps)
                #define D_HC_FM(TP) do { \
                    if (num_tokens == 1) { if (bf16_h0) L_HC_FM(TP, true, true);  else L_HC_FM(TP, true, false); } \
                    else                 { if (bf16_h0) L_HC_FM(TP, false, true); else L_HC_FM(TP, false, false); } \
                } while (0)
                if (tp == 4) D_HC_FM(4); else D_HC_FM(8);
                #undef D_HC_FM
                #undef L_HC_FM
                return;
            }
            if (topo.use_tree4) {
                float* p1b2 = static_cast<float*>(peers->b2[p1]);
                const bool is_hub = topo.is_tree4_hub;
                #define L_HC_T4(ST, HUB, BH0) sybila_xgmi::xgmi_ar_hc_decode_tree4_2048_kernel<ST, HUB, BH0><<<num_tokens, 256, 0, stream>>>( \
                    lb0, lb1, lb2, pb0, pb1, p1b2, lfl, p1fl, p2fl, seq_counter_dev, lt, ring_dim, \
                    partial_in, in_is_f32, shared_in_bf16, static_cast<uint16_t*>(y_out_bf16), \
                    static_cast<const uint16_t*>(h_in_bf16), inj_w_f32, static_cast<uint16_t*>(h_out_bf16), \
                    static_cast<const uint16_t*>(next_hc_norm_w), static_cast<uint16_t*>(h_norm_out_bf16), eps)
                #define D_HC_T4(ST) do { \
                    if (bf16_h0) { if (is_hub) L_HC_T4(ST, true, true);  else L_HC_T4(ST, false, true); } \
                    else         { if (is_hub) L_HC_T4(ST, true, false); else L_HC_T4(ST, false, false); } \
                } while (0)
                if (num_tokens == 1) D_HC_T4(true); else D_HC_T4(false);
                #undef D_HC_T4
                #undef L_HC_T4
                return;
            }
            if (!(topo.cube_coord_ok && (tp == 4 || tp == 8) && num_tokens >= 64)) {
                #define L_HC_DEC(TP, ST, BH0) sybila_xgmi::xgmi_ar_hc_decode_2048_kernel<TP, ST, BH0><<<num_tokens, 256, 0, stream>>>( \
                    lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, ring_dim, \
                    partial_in, in_is_f32, shared_in_bf16, static_cast<uint16_t*>(y_out_bf16), \
                    static_cast<const uint16_t*>(h_in_bf16), inj_w_f32, static_cast<uint16_t*>(h_out_bf16), \
                    static_cast<const uint16_t*>(next_hc_norm_w), static_cast<uint16_t*>(h_norm_out_bf16), eps)
                #define D_HC_DEC(TP) do { \
                    if (num_tokens == 1) { if (bf16_h0) L_HC_DEC(TP, true, true);  else L_HC_DEC(TP, true, false); } \
                    else                 { if (bf16_h0) L_HC_DEC(TP, false, true); else L_HC_DEC(TP, false, false); } \
                } while (0)
                if (tp == 2)      D_HC_DEC(2);
                else if (tp == 4) D_HC_DEC(4);
                else              D_HC_DEC(8);
                #undef D_HC_DEC
                #undef L_HC_DEC
                return;
            }
        }

        // 2. Prefill Qwen4 HC AR: Tree4 / Token-Partitioned FP32-Exact RS+AG (TP=4/8, T>=64) / Chunked 16B BF16_HOP0!
        const int64_t max_toks_chunk = (sybila_xgmi::host_ring_rows(peers) * ring_dim) / 2048LL;
        if (max_toks_chunk <= 0) return;
        const int32_t step_toks = (max_toks_chunk > 0x7FFFFFFFLL) ? 0x7FFFFFFF : int32_t(max_toks_chunk);
        const unsigned grid = sybila_xgmi::host_select_pf_grid(topo, tp, (num_tokens >= 64) ? 64u : 8u);

        auto launch_hc_pf_chunk = [&](int32_t off, int32_t chunk) {
            const unsigned g = sybila_xgmi::host_select_pf_grid(topo, tp, (chunk >= 64) ? 64u : 8u);
            #define L_HC_PF(TP, BH0) sybila_xgmi::xgmi_ar_hc_prefill_2048_kernel<TP, BH0><<<g, 256, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, \
                partial_in, in_is_f32, shared_in_bf16, static_cast<uint16_t*>(y_out_bf16), \
                static_cast<const uint16_t*>(h_in_bf16), inj_w_f32, static_cast<uint16_t*>(h_out_bf16), \
                static_cast<const uint16_t*>(next_hc_norm_w), static_cast<uint16_t*>(h_norm_out_bf16), off, chunk, eps)
            if (tp == 2)      { if (bf16_h0_pf) L_HC_PF(2, true); else L_HC_PF(2, false); }
            else if (tp == 4) { if (bf16_h0_pf) L_HC_PF(4, true); else L_HC_PF(4, false); }
            else              { if (bf16_h0_pf) L_HC_PF(8, true); else L_HC_PF(8, false); }
            #undef L_HC_PF
        };

        if (topo.use_tree4) {
            float* p1b2 = static_cast<float*>(peers->b2[p1]);
            const bool is_hub = topo.is_tree4_hub;
            for (int32_t off = 0; off < num_tokens; off += step_toks) {
                const int32_t chunk = (num_tokens - off < step_toks) ? (num_tokens - off) : step_toks;
                #define L_HC_PF_T4(HUB, BH0) sybila_xgmi::xgmi_ar_hc_prefill_tree4_2048_kernel<HUB, BH0><<<grid, 256, 0, stream>>>( \
                    lb0, lb1, lb2, pb0, pb1, p1b2, lfl, p1fl, p2fl, seq_counter_dev, lt, \
                    partial_in, in_is_f32, shared_in_bf16, static_cast<uint16_t*>(y_out_bf16), \
                    static_cast<const uint16_t*>(h_in_bf16), inj_w_f32, static_cast<uint16_t*>(h_out_bf16), \
                    static_cast<const uint16_t*>(next_hc_norm_w), static_cast<uint16_t*>(h_norm_out_bf16), off, chunk, eps)
                if (bf16_h0_pf) { if (is_hub) L_HC_PF_T4(true, true);  else L_HC_PF_T4(false, true); }
                else            { if (is_hub) L_HC_PF_T4(true, false); else L_HC_PF_T4(false, false); }
                #undef L_HC_PF_T4
            }
            return;
        }

        if (topo.cube_coord_ok && (tp == 4 || tp == 8) && num_tokens >= tp) {
            const int64_t rsag_step64 = (tp == 4) ? ((max_toks_chunk / 4LL) * 4LL)
                                                  : ((max_toks_chunk / 6LL) * 8LL);
            if (rsag_step64 >= tp) {
                const int32_t rsag_step = (rsag_step64 > 0x7FFFFFF0LL) ? 0x7FFFFFF0 : int32_t(rsag_step64);
                const int32_t main_toks = (num_tokens / tp) * tp;
                float* p1b2 = static_cast<float*>(peers->b2[p1]);
                for (int32_t off = 0; off < main_toks; off += rsag_step) {
                    const int32_t chunk = (main_toks - off < rsag_step) ? (main_toks - off) : rsag_step;
                    if (tp == 4) {
                        float* p2b2 = static_cast<float*>(peers->b2[p2]);
                        #define L_HCRS4(BH0) sybila_xgmi::xgmi_ar_hc_prefill_rsag_tp4_2048_kernel<BH0><<<grid, 256, 0, stream>>>( \
                            lb0, lb1, lb2, pb0, pb1, p2b2, p1b2, lfl, p1fl, p2fl, seq_counter_dev, lt, topo.cube_coord, \
                            partial_in, in_is_f32, shared_in_bf16, static_cast<uint16_t*>(y_out_bf16), \
                            static_cast<const uint16_t*>(h_in_bf16), inj_w_f32, static_cast<uint16_t*>(h_out_bf16), \
                            static_cast<const uint16_t*>(next_hc_norm_w), static_cast<uint16_t*>(h_norm_out_bf16), off, chunk, eps)
                        if (bf16_h0_pf) L_HCRS4(true); else L_HCRS4(false);
                        #undef L_HCRS4
                    } else {
                        #define L_HCRS8(BH0) sybila_xgmi::xgmi_ar_hc_prefill_rsag_tp8_2048_kernel<BH0><<<grid, 256, 0, stream>>>( \
                            lb0, lb1, lb2, pb0, pb1, pb2, p1b2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, topo.cube_coord, \
                            partial_in, in_is_f32, shared_in_bf16, static_cast<uint16_t*>(y_out_bf16), \
                            static_cast<const uint16_t*>(h_in_bf16), inj_w_f32, static_cast<uint16_t*>(h_out_bf16), \
                            static_cast<const uint16_t*>(next_hc_norm_w), static_cast<uint16_t*>(h_norm_out_bf16), off, chunk, eps)
                        if (bf16_h0_pf) L_HCRS8(true); else L_HCRS8(false);
                        #undef L_HCRS8
                    }
                }
                if (main_toks < num_tokens) {
                    launch_hc_pf_chunk(main_toks, num_tokens - main_toks);
                }
                return;
            }
        }

        for (int32_t off = 0; off < num_tokens; off += step_toks) {
            const int32_t chunk = (num_tokens - off < step_toks) ? (num_tokens - off) : step_toks;
            launch_hc_pf_chunk(off, chunk);
        }
        return;
    }

    // Generic hidden_size != 2048: unfused AR into y_out_bf16 + TP1 HC epilogue!
    if (y_out_bf16 != nullptr) {
        cdna::sybila_xgmi_allreduce(peers, partial_in, in_is_f32, shared_in_bf16, 1, y_out_bf16, num_tokens, hidden_size, seq_counter_dev, stream);
        sybila_xgmi::hc_tp1_generic_kernel<<<num_tokens, 256, 0, stream>>>(
            y_out_bf16, 0, nullptr, nullptr,
            static_cast<const uint16_t*>(h_in_bf16), inj_w_f32,
            static_cast<uint16_t*>(h_out_bf16), static_cast<const uint16_t*>(next_hc_norm_w),
            static_cast<uint16_t*>(h_norm_out_bf16), num_tokens, hidden_size, eps);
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
    if (num_tokens <= 0 || hidden_size <= 0) return;
    const int32_t tp = (peers != nullptr) ? peers->tp_size : 1;

    if (tp <= 1) {
        if (hidden_size == 5120) {
            sybila_xgmi::mhc_tp1_5120_kernel<<<num_tokens, 640, 0, stream>>>(
                partial_in, in_is_f32, extra_in_bf16,
                static_cast<const uint4*>(res_in_4h_bf16), post_mix_f32, comb_mix_f32, pre_mix_f32,
                static_cast<const uint4*>(norm_w_bf16), static_cast<uint4*>(res_out_4h_bf16),
                static_cast<uint4*>(out_normed_bf16), static_cast<uint4*>(aux_staging_bf16),
                aux_slot, num_tokens, eps);
        } else {
            sybila_xgmi::mhc_tp1_generic_kernel<<<num_tokens, 256, 0, stream>>>(
                partial_in, in_is_f32, extra_in_bf16,
                static_cast<const uint16_t*>(res_in_4h_bf16), post_mix_f32, comb_mix_f32, pre_mix_f32,
                static_cast<const uint16_t*>(norm_w_bf16), static_cast<uint16_t*>(res_out_4h_bf16),
                static_cast<uint16_t*>(out_normed_bf16), static_cast<uint16_t*>(aux_staging_bf16),
                aux_slot, num_tokens, hidden_size, eps);
        }
        return;
    }

    if (!sybila_xgmi::host_valid_peers(peers)) return;
    const int32_t r = peers->rank, p1 = peers->peer1;
    const int32_t p2 = (tp >= 4) ? peers->peer2 : r;
    const int32_t p3 = (tp >= 8) ? peers->peer3 : r;
    const uint32_t lt = sybila_xgmi::host_lt_mask(peers);
    const int64_t ring_dim = sybila_xgmi::host_ring_dim(peers);

    float* lb0 = static_cast<float*>(peers->b0[r]);  float* lb1 = static_cast<float*>(peers->b1[r]);  float* lb2 = static_cast<float*>(peers->b2[r]);
    float* pb0 = static_cast<float*>(peers->b0[p1]); float* pb1 = static_cast<float*>(peers->b1[p2]); float* pb2 = static_cast<float*>(peers->b2[p3]);
    uint64_t* lfl = peers->flags[r], *p1fl = peers->flags[p1], *p2fl = peers->flags[p2], *p3fl = peers->flags[p3];

    if (hidden_size == 5120) {
        const bool bf16_h0 = (in_is_f32 == 0) && (extra_in_bf16 == nullptr) &&
                             ((ring_dim & 3) == 0) && ((reinterpret_cast<uintptr_t>(partial_in) & 15u) == 0u);
        if (num_tokens <= sybila_xgmi::kRingMaxToks && 5120 <= ring_dim && sybila_xgmi::host_ring_decode_ok(peers)) {
            if (tp == 2) {
                #define L_MHC_DEC2(ST, BH0) sybila_xgmi::xgmi_ar_mhc_decode_5120_kernel<2, ST, BH0><<<num_tokens, 640, 0, stream>>>( \
                    lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, ring_dim, \
                    partial_in, in_is_f32, extra_in_bf16, \
                    static_cast<const uint4*>(res_in_4h_bf16), post_mix_f32, comb_mix_f32, pre_mix_f32, \
                    static_cast<const uint4*>(norm_w_bf16), static_cast<uint4*>(res_out_4h_bf16), \
                    static_cast<uint4*>(out_normed_bf16), static_cast<uint4*>(aux_staging_bf16), aux_slot, eps)
                if (num_tokens == 1) { if (bf16_h0) L_MHC_DEC2(true, true);  else L_MHC_DEC2(true, false); }
                else                 { if (bf16_h0) L_MHC_DEC2(false, true); else L_MHC_DEC2(false, false); }
                #undef L_MHC_DEC2
                return;
            }
            const auto topo = sybila_xgmi::host_resolve_topo(peers);
            if (topo.use_tree4) {
                float* p1b2 = static_cast<float*>(peers->b2[p1]);
                const bool is_hub = topo.is_tree4_hub;
                #define L_MHC_T4(ST, HUB, BH0) sybila_xgmi::xgmi_ar_mhc_decode_tree4_5120_kernel<ST, HUB, BH0><<<num_tokens, 640, 0, stream>>>( \
                    lb0, lb1, lb2, pb0, pb1, p1b2, lfl, p1fl, p2fl, seq_counter_dev, lt, ring_dim, \
                    partial_in, in_is_f32, extra_in_bf16, \
                    static_cast<const uint4*>(res_in_4h_bf16), post_mix_f32, comb_mix_f32, pre_mix_f32, \
                    static_cast<const uint4*>(norm_w_bf16), static_cast<uint4*>(res_out_4h_bf16), \
                    static_cast<uint4*>(out_normed_bf16), static_cast<uint4*>(aux_staging_bf16), aux_slot, eps)
                #define D_MHC_T4(ST) do { \
                    if (bf16_h0) { if (is_hub) L_MHC_T4(ST, true, true);  else L_MHC_T4(ST, false, true); } \
                    else         { if (is_hub) L_MHC_T4(ST, true, false); else L_MHC_T4(ST, false, false); } \
                } while (0)
                if (num_tokens == 1) D_MHC_T4(true); else D_MHC_T4(false);
                #undef D_MHC_T4
                #undef L_MHC_T4
                return;
            }
            #define L_MHC_DEC(TP, ST, BH0) sybila_xgmi::xgmi_ar_mhc_decode_5120_kernel<TP, ST, BH0><<<num_tokens, 640, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, ring_dim, \
                partial_in, in_is_f32, extra_in_bf16, \
                static_cast<const uint4*>(res_in_4h_bf16), post_mix_f32, comb_mix_f32, pre_mix_f32, \
                static_cast<const uint4*>(norm_w_bf16), static_cast<uint4*>(res_out_4h_bf16), \
                static_cast<uint4*>(out_normed_bf16), static_cast<uint4*>(aux_staging_bf16), aux_slot, eps)
            #define D_MHC_DEC(TP) do { \
                if (num_tokens == 1) { if (bf16_h0) L_MHC_DEC(TP, true, true);  else L_MHC_DEC(TP, true, false); } \
                else                 { if (bf16_h0) L_MHC_DEC(TP, false, true); else L_MHC_DEC(TP, false, false); } \
            } while (0)
            if (tp == 4) D_MHC_DEC(4);
            else         D_MHC_DEC(8);
            #undef D_MHC_DEC
            #undef L_MHC_DEC
            return;
        }
        const auto topo = sybila_xgmi::host_resolve_topo(peers);
        const int64_t max_toks_chunk = (sybila_xgmi::host_ring_rows(peers) * ring_dim) / 5120LL;
        if (max_toks_chunk <= 0) return;
        const int32_t step_toks = (max_toks_chunk > 0x7FFFFFFFLL) ? 0x7FFFFFFF : int32_t(max_toks_chunk);
        const unsigned grid = sybila_xgmi::host_select_pf_grid(topo, tp, (num_tokens >= 64) ? 64u : 8u);
        for (int32_t off = 0; off < num_tokens; off += step_toks) {
            const int32_t chunk = (num_tokens - off < step_toks) ? (num_tokens - off) : step_toks;
            #define L_MHC_PF(TP) sybila_xgmi::xgmi_ar_mhc_prefill_5120_kernel<TP><<<grid, 640, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, \
                partial_in, in_is_f32, extra_in_bf16, \
                static_cast<const uint4*>(res_in_4h_bf16), post_mix_f32, comb_mix_f32, pre_mix_f32, \
                static_cast<const uint4*>(norm_w_bf16), static_cast<uint4*>(res_out_4h_bf16), \
                static_cast<uint4*>(out_normed_bf16), static_cast<uint4*>(aux_staging_bf16), aux_slot, off, chunk, eps)
            if (tp == 2)      L_MHC_PF(2);
            else if (tp == 4) L_MHC_PF(4);
            else              L_MHC_PF(8);
            #undef L_MHC_PF
        }
        return;
    }

    // Generic hidden_size != 5120: reduce into out_normed_bf16 (or scratch) + TP1 mHC epilogue
    if (out_normed_bf16 != nullptr) {
        cdna::sybila_xgmi_allreduce(peers, partial_in, in_is_f32, extra_in_bf16, 1, out_normed_bf16, num_tokens, hidden_size, seq_counter_dev, stream);
        sybila_xgmi::mhc_tp1_generic_kernel<<<num_tokens, 256, 0, stream>>>(
            out_normed_bf16, 0, nullptr,
            static_cast<const uint16_t*>(res_in_4h_bf16), post_mix_f32, comb_mix_f32, pre_mix_f32,
            static_cast<const uint16_t*>(norm_w_bf16), static_cast<uint16_t*>(res_out_4h_bf16),
            static_cast<uint16_t*>(out_normed_bf16), static_cast<uint16_t*>(aux_staging_bf16),
            aux_slot, num_tokens, hidden_size, eps);
    }
}

} // namespace sybila::kernels::cdna
