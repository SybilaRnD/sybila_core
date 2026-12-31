// ============================================================================
// sybila_core: Unified 64-Bit Wrap-Free Wait-Free UVA P2P xGMI Collectives
//
// Exports (include/sybila/ops.h Section A1):
//   - sybila_xgmi_barrier                   (1x wbl2, s_sleep 1, 1x invl2+wbinvl1, flags[256..319])
//   - sybila_xgmi_allreduce                 (dim 768/2048/3072/3840/5120/6144/7168 + arbitrary!)
//   - sybila_xgmi_allgather                 (gather_dim=0 [tp,T,C] & 1 [T,tp*C], any cube topo!)
//   - sybila_xgmi_argmax_reduce             (0ULL -> 0 guard, auto-reset, Tree4 + Butterfly!)
//   - sybila_uva_p2p_copy_bf16              (vectorized 16B nontemporal UVA P2P copy + tail)
//   - sybila_xgmi_ar_wide_write_read_norm   (3-stream WideRes + #173 single-stream MTP + latent!)
//   - sybila_xgmi_ar_hc_combine_norm        (Qwen4 4-stream HC inject + Gemma RMSNorm, honors eps!)
//   - sybila_xgmi_ar_mhc_combine_norm       (DSV4.1 4-stream mHC post/collapse/RMSNorm/aux_mean!)
//
// gfx90a Memory Coherence & ISA Guarantees:
//   - NEVER -ffast-math, NEVER -fgpu-flush-denormals-to-zero.
//   - 0 VGPR/SGPR spills & 0 B private_segment_fixed_size across all kernels.
//   - LLVM IR __builtin_nontemporal_{load,store} -> glc+slc with full GCNHazardRecognizer.
//   - PER-WAVE `s_waitcnt vmcnt(0)` STRICTLY BEFORE `__syncthreads()` ahead of EVERY peer signal!
//   - 0 decode `buffer_wbl2` / `buffer_invl2`; quiet `s_sleep 1` spin; 64-CTA 1-token/CTA ring!
//   - #171 2x Hop-0 BF16 bandwidth optimization on TP4 Direct-Link Tree (T >= 16, in_is_f32 == 0).
// ============================================================================

#include "sybila/ops.h"
#include "kernels/core/arch_traits.cuh"
#include <hip/hip_runtime.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>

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

__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }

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

__device__ __forceinline__ void xgmi_signal_uc64(uint64_t* peer_flag, uint64_t seq) {
    asm volatile("" ::: "memory");
    __hip_atomic_store(peer_flag, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Quiet s_sleep 1 spin-wait with 0-cycle fast path (#166 fix -> cuts uncached HBM contention 8-16x!)
__device__ __forceinline__ void xgmi_wait_ge_uc64(const uint64_t* flag, uint64_t target) {
    if (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) >= target) {
        asm volatile("" ::: "memory");
        return;
    }
    __builtin_amdgcn_s_setprio(0);
    while (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < target) {
        asm volatile("s_sleep 1" ::: "memory");
    }
    __builtin_amdgcn_s_setprio(1);
    asm volatile("" ::: "memory");
}

__device__ __forceinline__ void xgmi_wait_ge_sleep64(const uint64_t* flag, uint64_t target) {
    while (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < target) {
        asm volatile("s_sleep 1" ::: "memory");
    }
    asm volatile("" ::: "memory");
}

// ONLY for Hop 0 of standalone sybila_xgmi_barrier (1x buffer_wbl2)
__device__ __forceinline__ void xgmi_signal_sys_rel64(uint64_t* peer_flag, uint64_t seq) {
    __hip_atomic_store(peer_flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// ============================================================================
// Wave64 & Block Reductions (100% deterministic!)
// ============================================================================
__device__ __forceinline__ float warp_sum_f32(float v) {
    uint32_t vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(vi, 0xB1, 0xF, 0xF, true));
    vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(vi, 0x4E, 0xF, 0xF, true));
    vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(vi, (4 << 10) | 0x1F));
    vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(vi, (8 << 10) | 0x1F));
    vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(vi, (16 << 10) | 0x1F));
    v += __shfl_xor(v, 32);
    return v;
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

// Auto-detect asymmetric TP=4 topology honoring peers->topo_mode and SYBILA_XGMI_DIRECT_TREE
static inline int detect_tp4_tree_hub_parity(const SybilaXgmiPeers* peers) {
    if (peers == nullptr || peers->tp_size != 4) return -1;
    if (peers->topo_mode == 2) return -1; // force Butterfly

    int mode = (peers->topo_mode == 1) ? 1 : 2; // 1 = force Tree, 2 = auto
    if (mode == 2) {
        const char* env = std::getenv("SYBILA_XGMI_DIRECT_TREE");
        if (env != nullptr) {
            if (env[0] == '0') return -1;
            if (env[0] == '1') mode = 1;
        }
    }

    static std::mutex g_mu;
    static const void* g_cached_b0[4] = {nullptr, nullptr, nullptr, nullptr};
    static int g_cached_auto_parity   = -1;
    static int g_cached_forced_parity = 0;

    static std::atomic<const void*> g_fast_b0{nullptr};
    static std::atomic<int> g_fast_auto{-1};
    static std::atomic<int> g_fast_forced{0};

    if (g_fast_b0.load(std::memory_order_acquire) == peers->b0[0] && peers->b0[0] != nullptr) {
        return (mode == 1) ? g_fast_forced.load(std::memory_order_relaxed)
                           : g_fast_auto.load(std::memory_order_relaxed);
    }

    std::lock_guard<std::mutex> lk(g_mu);
    if (g_cached_b0[0] == peers->b0[0] && g_cached_b0[1] == peers->b0[1] &&
        g_cached_b0[2] == peers->b0[2] && g_cached_b0[3] == peers->b0[3] &&
        peers->b0[0] != nullptr) {
        return (mode == 1) ? g_cached_forced_parity : g_cached_auto_parity;
    }

    int devs[4] = {-1, -1, -1, -1};
    bool all_ok = true;
    for (int r = 0; r < 4; ++r) {
        hipPointerAttribute_t attr{};
        if (peers->b0[r] == nullptr || hipPointerGetAttributes(&attr, peers->b0[r]) != hipSuccess) {
            all_ok = false;
            break;
        }
        devs[r] = attr.device;
    }

    int auto_parity   = -1;
    int forced_parity = 0;
    if (all_ok && devs[0] != devs[1] && devs[2] != devs[3] && devs[0] != devs[2] && devs[1] != devs[3]) {
        uint32_t lt = 0, h01 = 0, h23 = 0, h02 = 0, h13 = 0;
        const bool ok01 = (hipExtGetLinkTypeAndHopCount(devs[0], devs[1], &lt, &h01) == hipSuccess);
        const bool ok23 = (hipExtGetLinkTypeAndHopCount(devs[2], devs[3], &lt, &h23) == hipSuccess);
        const bool ok02 = (hipExtGetLinkTypeAndHopCount(devs[0], devs[2], &lt, &h02) == hipSuccess);
        const bool ok13 = (hipExtGetLinkTypeAndHopCount(devs[1], devs[3], &lt, &h13) == hipSuccess);
        if (ok01 && ok23 && ok02 && ok13 && h01 == 1 && h23 == 1) {
            if (h02 == 1 && h13 > 1)      { auto_parity = 0; forced_parity = 0; }
            else if (h13 == 1 && h02 > 1) { auto_parity = 1; forced_parity = 1; }
            else                          { forced_parity = (h13 < h02) ? 1 : 0; }
        }
    }

    for (int r = 0; r < 4; ++r) g_cached_b0[r] = peers->b0[r];
    g_cached_auto_parity   = auto_parity;
    g_cached_forced_parity = forced_parity;
    g_fast_auto.store(auto_parity, std::memory_order_relaxed);
    g_fast_forced.store(forced_parity, std::memory_order_relaxed);
    g_fast_b0.store(peers->b0[0], std::memory_order_release);
    return (mode == 1) ? forced_parity : auto_parity;
}

// ============================================================================
// Payload Load/Store Helpers
// ============================================================================
__device__ __forceinline__ void load_local_8(
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const void* __restrict__ extra_bf16, int32_t add_extra,
    int64_t tok_elem_base, int tid, float out[8]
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

__device__ __forceinline__ void store_f32_8_uc(float* __restrict__ dst, int64_t base, int tid, const float in[8]) {
    float4* df = reinterpret_cast<float4*>(dst + base);
    glc_slc_store_f4(&df[tid * 2],     make_float4(in[0], in[1], in[2], in[3]));
    glc_slc_store_f4(&df[tid * 2 + 1], make_float4(in[4], in[5], in[6], in[7]));
}

__device__ __forceinline__ void load_f32_8_glc(const float* __restrict__ src, int64_t base, int tid, float out[8]) {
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
    uint64_t* p1_flags, uint64_t* p2_flags, uint64_t* p3_flags, uint64_t target
) {
    xgmi_signal_uc64(&p1_flags[kU64PfFree0], target);
    if constexpr (TP_SIZE >= 4) xgmi_signal_uc64(&p2_flags[kU64PfFree1], target);
    if constexpr (TP_SIZE >= 8) xgmi_signal_uc64(&p3_flags[kU64PfFree2], target);
}

template <int TP_SIZE>
__device__ __forceinline__ void xgmi_pf_wait_all_free(const uint64_t* local_flags, uint64_t target) {
    xgmi_wait_ge_sleep64(&local_flags[kU64PfFree0], target);
    if constexpr (TP_SIZE >= 4) xgmi_wait_ge_sleep64(&local_flags[kU64PfFree1], target);
    if constexpr (TP_SIZE >= 8) xgmi_wait_ge_sleep64(&local_flags[kU64PfFree2], target);
}

template <int TP_SIZE>
__device__ __forceinline__ void xgmi_pf_entry_barrier(
    uint64_t* local_flags, uint64_t* p1_flags, uint64_t* p2_flags, uint64_t* p3_flags,
    uint64_t seq, uint32_t num_ctas
) {
    const uint64_t wake_target = seq * 8ULL + 0ULL;
    if (threadIdx.x == 0) {
        uint32_t arr = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64PfArr), 1u,
                                              __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (arr == num_ctas) {
            __hip_atomic_store(u32_ptr(local_flags, kU64PfArr), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t enter_val = seq * 2ULL - 1ULL;
            xgmi_pf_signal_all_free<TP_SIZE>(p1_flags, p2_flags, p3_flags, enter_val);
            xgmi_pf_wait_all_free<TP_SIZE>(local_flags, enter_val);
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
            xgmi_signal_uc64(&peer_flags[u64_data_off], seq);
            xgmi_wait_ge_sleep64(&local_flags[u64_data_off], seq);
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
    uint64_t* seq_counter_dev, uint64_t seq, uint32_t num_ctas
) {
    wave_drain_vmcnt();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t arr = __hip_atomic_fetch_add(u32_ptr(local_flags, kU64PfArr), 1u,
                                              __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (arr == num_ctas) {
            __hip_atomic_store(u32_ptr(local_flags, kU64PfArr), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t exit_val = seq * 2ULL;
            xgmi_pf_signal_all_free<TP_SIZE>(p1_flags, p2_flags, p3_flags, exit_val);
            xgmi_pf_wait_all_free<TP_SIZE>(local_flags, exit_val);
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev != nullptr) {
                __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

// ============================================================================
// 1. Standalone Wait-Free UVA P2P Hypercube Barrier (TP2/4/8, flags[256..319])
//    1x buffer_wbl2 (Hop 0), s_sleep 1, 1x buffer_invl2 + buffer_wbinvl1_vol on exit!
// ============================================================================
template <int TP_SIZE>
__global__ __launch_bounds__(64)
void xgmi_barrier_kernel(
    uint64_t* __restrict__ local_flags,
    uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ p2_flags,
    uint64_t* __restrict__ p3_flags
) {
    if (threadIdx.x != 0) return;

    const uint64_t seq =
        __hip_atomic_load(&local_flags[kU64BarSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    xgmi_signal_sys_rel64(&p1_flags[kU64Bar0], seq);
    xgmi_wait_ge_sleep64(&local_flags[kU64Bar0], seq);

    if constexpr (TP_SIZE >= 4) {
        xgmi_signal_uc64(&p2_flags[kU64Bar1], seq);
        xgmi_wait_ge_sleep64(&local_flags[kU64Bar1], seq);
    }
    if constexpr (TP_SIZE >= 8) {
        xgmi_signal_uc64(&p3_flags[kU64Bar2], seq);
        xgmi_wait_ge_sleep64(&local_flags[kU64Bar2], seq);
    }

    sybila::kernels::core::cdna_inv_l2_l1();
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

// 1-CTA/token Ring AllReduce for dim=768 (64 thr * 12 = 768)
template <int TP_SIZE, bool SINGLE_TOK>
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
    __shared__ uint64_t s_seq;
    const int bid  = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int lane = int(threadIdx.x);
    if (lane == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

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

    __syncthreads();
    const uint64_t seq = s_seq;
    const int64_t ring_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid) * ring_dim;

    store_f32_12_uc(p1_b0, ring_base, lane, v);
    wave_drain_vmcnt();
    __syncthreads();
    if (lane == 0) { xgmi_signal_uc64(&p1_flags[kU64Data0 + bid], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data0 + bid], seq); }
    __syncthreads();
    {
        float pv[12];
        load_f32_12_glc(local_b0, ring_base, lane, pv);
        const bool lt1 = (lt_mask & 1u) != 0u;
        #pragma unroll
        for (int i = 0; i < 12; ++i) v[i] = det_add(v[i], pv[i], lt1);
    }
    if constexpr (TP_SIZE >= 4) {
        store_f32_12_uc(p2_b1, ring_base, lane, v);
        wave_drain_vmcnt();
        __syncthreads();
        if (lane == 0) { xgmi_signal_uc64(&p2_flags[kU64Data1 + bid], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data1 + bid], seq); }
        __syncthreads();
        float pv[12];
        load_f32_12_glc(local_b1, ring_base, lane, pv);
        const bool lt2 = (lt_mask & 2u) != 0u;
        #pragma unroll
        for (int i = 0; i < 12; ++i) v[i] = det_add(v[i], pv[i], lt2);
    }
    if constexpr (TP_SIZE >= 8) {
        store_f32_12_uc(p3_b2, ring_base, lane, v);
        wave_drain_vmcnt();
        __syncthreads();
        if (lane == 0) { xgmi_signal_uc64(&p3_flags[kU64Data2 + bid], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data2 + bid], seq); }
        __syncthreads();
        float pv[12];
        load_f32_12_glc(local_b2, ring_base, lane, pv);
        const bool lt3 = (lt_mask & 4u) != 0u;
        #pragma unroll
        for (int i = 0; i < 12; ++i) v[i] = det_add(v[i], pv[i], lt3);
    }

    if (!extra_before_ar && extra_bf16 != nullptr) {
        float ex[12];
        load_bf16_12(extra_bf16 + tok_base, lane, ex);
        #pragma unroll
        for (int i = 0; i < 12; ++i) v[i] = bf16_to_f32(f32_to_bf16_rne(v[i])) + ex[i];
    }
    store_bf16_12(out_bf16 + tok_base, lane, v);

    if constexpr (SINGLE_TOK) {
        if (lane == 0) {
            __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        __syncthreads();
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

// 1-CTA/token Ring AllReduce for dims divisible by 8 (2048, 3072, 3840, 5120, 6144, 7168!)
// VEC_PASSES = 1 (8 elems/thr: 2048/3072/3840/5120) or 2 (16 elems/thr: 6144/7168).
template <int TP_SIZE, bool SINGLE_TOK, int BLOCK_THR, int VEC_PASSES>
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
    __shared__ uint64_t s_seq;
    const int bid = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int dim8 = dim >> 3;
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    const int64_t tok_base = int64_t(bid) * dim;
    float v[VEC_PASSES][8];
    #pragma unroll
    for (int p = 0; p < VEC_PASSES; ++p) {
        const int idx8 = p * BLOCK_THR + tid;
        if (idx8 < dim8) load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, tok_base, idx8, v[p]);
    }

    __syncthreads();
    const uint64_t seq = s_seq;
    const int64_t ring_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid) * ring_dim;

    #pragma unroll
    for (int p = 0; p < VEC_PASSES; ++p) {
        const int idx8 = p * BLOCK_THR + tid;
        if (idx8 < dim8) store_f32_8_uc(p1_b0, ring_base, idx8, v[p]);
    }
    wave_drain_vmcnt();
    __syncthreads();
    if (tid == 0) { xgmi_signal_uc64(&p1_flags[kU64Data0 + bid], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data0 + bid], seq); }
    __syncthreads();
    {
        const bool lt1 = (lt_mask & 1u) != 0u;
        #pragma unroll
        for (int p = 0; p < VEC_PASSES; ++p) {
            const int idx8 = p * BLOCK_THR + tid;
            if (idx8 < dim8) {
                float pv[8];
                load_f32_8_glc(local_b0, ring_base, idx8, pv);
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
        if (tid == 0) { xgmi_signal_uc64(&p2_flags[kU64Data1 + bid], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data1 + bid], seq); }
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
        if (tid == 0) { xgmi_signal_uc64(&p3_flags[kU64Data2 + bid], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data2 + bid], seq); }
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

// TP=4 Asymmetric Direct-Link Tree AllReduce (1-CTA/tok, T<=64, #171 2x BF16 Hop-0 when BF16_HOP0!)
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
    const int bid  = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int dim8 = dim >> 3;
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    const int64_t tok_base = int64_t(bid) * dim;
    float v[8];
    uint4 raw_bf16 = make_uint4(0u, 0u, 0u, 0u);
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
                // #171: send raw BF16 (16B instead of 32B -> 2x Hop-0 bandwidth, 100% bit-exact!)
                glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + ring_base) + tid, raw_bf16);
            } else {
                store_f32_8_uc(p1_b0, ring_base, tid, v);
            }
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) { xgmi_signal_uc64(&p1_flags[kU64Data0 + bid], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data2 + bid], seq); }
        __syncthreads();
        if (tid < dim8) load_f32_8_glc(local_b2, ring_base, tid, v);
    } else {
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data0 + bid], seq);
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
        if (tid == 0) { xgmi_signal_uc64(&p2_flags[kU64Data1 + bid], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data1 + bid], seq); }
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
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data2 + bid], seq);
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

// Prefill / Arbitrary-Dim AllReduce (chunked to fit 512 * ring_dim floats cleanly!)
template <int TP_SIZE>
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
    const int tid = int(threadIdx.x);
    const int bid = int(blockIdx.x);
    const int nctas = int(gridDim.x);
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq = s_seq;

    xgmi_pf_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq, static_cast<uint32_t>(nctas));

    const int64_t lo = (int64_t(bid) * chunk_elems) / nctas;
    const int64_t hi = (int64_t(bid + 1) * chunk_elems) / nctas;
    const float*    pf = static_cast<const float*>(partial_in) + elem_offset;
    const uint16_t* pb = static_cast<const uint16_t*>(partial_in) + elem_offset;
    const uint16_t* eb = (extra_bf16 != nullptr) ? (extra_bf16 + elem_offset) : nullptr;
    uint16_t*       ob = out_bf16 + elem_offset;

    const bool lt1 = (lt_mask & 1u) != 0u;
    const bool lt2 = (lt_mask & 2u) != 0u;
    const bool lt3 = (lt_mask & 4u) != 0u;

    // Hop 0 -> p1_b0
    for (int64_t i = lo + tid; i < hi; i += 256) {
        float v = in_is_f32 ? pf[i] : bf16_to_f32(pb[i]);
        if (extra_before_ar && eb != nullptr) v += bf16_to_f32(eb[i]);
        __builtin_nontemporal_store(v, &p1_b0[i]);
    }
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, seq, 1ULL, static_cast<uint32_t>(nctas));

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
        xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, seq, 2ULL, static_cast<uint32_t>(nctas));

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
            xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, seq, 3ULL, static_cast<uint32_t>(nctas));

            for (int64_t i = lo + tid; i < hi; i += 256) {
                float v = det_add(__builtin_nontemporal_load(&local_b1[i]), __builtin_nontemporal_load(&local_b2[i]), lt3);
                if (!extra_before_ar && eb != nullptr) v = bf16_to_f32(f32_to_bf16_rne(v)) + bf16_to_f32(eb[i]);
                ob[i] = f32_to_bf16_rne(v);
            }
        }
    }

    xgmi_pf_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq, static_cast<uint32_t>(nctas));
}

// ============================================================================
// 3. General Self-Describing Hypercube AllGather (gather_dim=0 or 1, ANY cube topo!)
// ============================================================================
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
    int64_t elem_off, int64_t chunk_elems
) {
    // Buffer layout (8-byte header = 4x uint16_t rank IDs at offset 0..7 -> data starts at offset 8!):
    constexpr int64_t kHdr = 8;
    __shared__ uint64_t s_seq;
    __shared__ uint16_t s_ids[8];
    const int tid   = int(threadIdx.x);
    const int bid   = int(blockIdx.x);
    const int nctas = int(gridDim.x);
    const int gtid  = bid * 256 + tid;
    const int gstr  = nctas * 256;

    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq = s_seq;

    xgmi_pf_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq, static_cast<uint32_t>(nctas));

    const uint16_t* my_src = src_bf16 + elem_off;
    // Write my own slice directly to dst_bf16
    ag_write_slice_bf16(dst_bf16, my_rank, TP_SIZE, num_tokens, C, gather_dim, elem_off, chunk_elems, my_src, gtid, gstr);

    // Hop 0: send {my_rank, my_src} -> p1_b0
    if (gtid == 0) __builtin_nontemporal_store(uint16_t(my_rank), &p1_b0[0]);
    for (int64_t i = gtid; i < chunk_elems; i += gstr) {
        __builtin_nontemporal_store(my_src[i], &p1_b0[kHdr + i]);
    }
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, seq, 1ULL, static_cast<uint32_t>(nctas));

    if (tid == 0) {
        s_ids[0] = uint16_t(my_rank);
        s_ids[1] = __builtin_nontemporal_load(&local_b0[0]);
    }
    __syncthreads();

    // Write peer1's slice to dst_bf16 (via glc load from local_b0)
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
        // Hop 1: send 2 slices {ids[0], ids[1]} -> p2_b1
        if (gtid == 0) {
            __builtin_nontemporal_store(s_ids[0], &p2_b1[0]);
            __builtin_nontemporal_store(s_ids[1], &p2_b1[1]);
        }
        for (int64_t i = gtid; i < chunk_elems; i += gstr) {
            __builtin_nontemporal_store(my_src[i], &p2_b1[kHdr + i]);
            __builtin_nontemporal_store(__builtin_nontemporal_load(&local_b0[kHdr + i]), &p2_b1[kHdr + chunk_elems + i]);
        }
        xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, seq, 2ULL, static_cast<uint32_t>(nctas));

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
        // Hop 2: send 4 slices {ids[0..3]} -> p3_b2
        if (gtid < 4) __builtin_nontemporal_store(s_ids[gtid], &p3_b2[gtid]);
        for (int64_t i = gtid; i < chunk_elems; i += gstr) {
            __builtin_nontemporal_store(my_src[i], &p3_b2[kHdr + i]);
            __builtin_nontemporal_store(__builtin_nontemporal_load(&local_b0[kHdr + i]), &p3_b2[kHdr + chunk_elems + i]);
            __builtin_nontemporal_store(__builtin_nontemporal_load(&local_b1[kHdr + i]), &p3_b2[kHdr + 2 * chunk_elems + i]);
            __builtin_nontemporal_store(__builtin_nontemporal_load(&local_b1[kHdr + chunk_elems + i]), &p3_b2[kHdr + 3 * chunk_elems + i]);
        }
        xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, seq, 3ULL, static_cast<uint32_t>(nctas));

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

    xgmi_pf_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq, static_cast<uint32_t>(nctas));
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
    int32_t num_tokens
) {
    __shared__ uint64_t s_seq;
    const int tid = int(threadIdx.x);
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    uint64_t reg = 0ULL;
    if (tid < num_tokens) {
        reg = local_best_u64[tid];
        local_best_u64[tid] = 0ULL;
    }
    __syncthreads();
    const uint64_t seq = s_seq;
    const int64_t roff = int64_t(seq & 7ULL) * ring_slot_u64;

    if (tid < num_tokens) glc_slc_store_u64(&p1_b0[roff + tid], reg);
    wave_drain_vmcnt();
    __syncthreads();
    if (tid == 0) { xgmi_signal_uc64(&p1_flags[kU64Data0], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data0], seq); }
    __syncthreads();
    if (tid < num_tokens) {
        const uint64_t b = glc_load_u64(&local_b0[roff + tid]);
        if (b > reg) reg = b;
    }

    if constexpr (TP_SIZE >= 4) {
        if (tid < num_tokens) glc_slc_store_u64(&p2_b1[roff + tid], reg);
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) { xgmi_signal_uc64(&p2_flags[kU64Data1], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data1], seq); }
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
        if (tid == 0) { xgmi_signal_uc64(&p3_flags[kU64Data2], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data2], seq); }
        __syncthreads();
        if (tid < num_tokens) {
            const uint64_t b = glc_load_u64(&local_b2[roff + tid]);
            if (b > reg) reg = b;
        }
    }

    if (tid < num_tokens) {
        out_token_ids[tid] = (reg == 0ULL) ? 0 : static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(reg & 0xFFFFFFFFULL));
    }
    if (tid == 0) {
        __hip_atomic_store(&local_flags[kU64GlobalSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (seq_counter_dev) __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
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
    int32_t num_tokens
) {
    __shared__ uint64_t s_seq;
    const int tid = int(threadIdx.x);
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq = s_seq;

    xgmi_pf_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq, 1u);

    for (int t = tid; t < num_tokens; t += 256) glc_slc_store_u64(&p1_b0[t], local_best_u64[t]);
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, seq, 1ULL, 1u);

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
        xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, seq, 2ULL, 1u);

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
            xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, seq, 3ULL, 1u);
            for (int t = tid; t < num_tokens; t += 256) {
                uint64_t a = glc_load_u64(&local_b1[t]), b = glc_load_u64(&local_b2[t]);
                uint64_t best = (a >= b) ? a : b;
                out_token_ids[t] = (best == 0ULL) ? 0 : static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(best & 0xFFFFFFFFULL));
            }
        }
    }

    xgmi_pf_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq, 1u);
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
    float x1[8], x2[8], nw1[8], nw2[8];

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
                float rb[8];
                unpack_u4_bf16_to_f32(packed, rb);
                float sq = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) { x1[i] = rb[i]; x2[i] = rb[i]; sq += rb[i] * rb[i]; }
                const float ws = warp_sum_f32(sq);
                if (do_read1) { unpack_u4_bf16_to_f32(nw1_reg, nw1); if (lane == 0) s_wave1[wave] = ws; }
                if (do_read2) { unpack_u4_bf16_to_f32(nw2_reg, nw2); if (lane == 0) s_wave2[wave] = ws; }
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
                float rf1[3];
                load_read_factors(read_logit1, rf1);
                float sq1 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float xb = bf16_to_f32(f32_to_bf16_rne(fmaf(rf1[2], ns[2][i], fmaf(rf1[1], ns[1][i], rf1[0] * ns[0][i]))));
                    x1[i] = xb; sq1 += xb * xb;
                }
                unpack_u4_bf16_to_f32(nw1_reg, nw1);
                const float ws1 = warp_sum_f32(sq1);
                if (lane == 0) s_wave1[wave] = ws1;
            }
            if (do_read2) {
                float rf2[3];
                load_read_factors(read_logit2, rf2);
                float sq2 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float xb = bf16_to_f32(f32_to_bf16_rne(fmaf(rf2[2], ns[2][i], fmaf(rf2[1], ns[1][i], rf2[0] * ns[0][i]))));
                    x2[i] = xb; sq2 += xb * xb;
                }
                unpack_u4_bf16_to_f32(nw2_reg, nw2);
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
                float y1[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) y1[i] = (x1[i] * inv1) * nw1[i];
                out1_bf16[row_off] = pack_f32_to_u4_bf16(y1);
            }
            if (do_read2) {
                const float inv2 = rsqrtf(sum6_deterministic(s_wave2) * (1.0f / 3072.0f) + eps);
                float y2[8];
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

// 1-CTA/token Ring Wide AR (T <= 64, Butterfly TP=2/4/8)
template <int TP_SIZE, bool SINGLE_TOK, bool HAS_LATENT>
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
    __shared__ uint64_t s_seq;
    __shared__ float s_wave1[6], s_wave2[6];
    const int bid = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int tid = int(threadIdx.x);
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    float v_main[8], v_lat[12], lnw_reg[12];
    if (!HAS_LATENT || tid < 384) load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(bid) * 3072LL, tid, v_main);
    else if constexpr (HAS_LATENT) load_latent_12_f32(latent_partial_f32, int64_t(bid) * 768LL, tid - 384, v_lat);

    __syncthreads();
    const uint64_t seq = s_seq;
    const int64_t ring_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid) * ring_dim;

    const bool single_stream = (write_logit == nullptr && retention_logit == nullptr);
    const bool do_read1      = (norm_w1 != nullptr && out1_bf16 != nullptr && (single_stream || read_logit1 != nullptr));
    const bool do_read2      = (norm_w2 != nullptr && out2_bf16 != nullptr && (single_stream || read_logit2 != nullptr));
    const bool do_lat_norm   = HAS_LATENT && (latent_norm_w != nullptr && latent_out_bf16 != nullptr);
    uint4 si_reg[3], nw1_reg = make_uint4(0, 0, 0, 0), nw2_reg = make_uint4(0, 0, 0, 0);

    // Hop 0
    if (!HAS_LATENT || tid < 384) store_f32_8_uc(p1_b0, ring_base, tid, v_main);
    else if constexpr (HAS_LATENT) store_f32_12_uc(p1_b0, ring_base + 3072LL, tid - 384, v_lat);
    wave_drain_vmcnt();
    __syncthreads();
    if constexpr (TP_SIZE == 2) {
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data0 + bid], seq);
        prefetch_wide_epilogue_3072<HAS_LATENT>(bid, tid, single_stream, streams_in, do_read1, norm_w1, do_read2, norm_w2, do_lat_norm, latent_norm_w, si_reg, nw1_reg, nw2_reg, lnw_reg);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data0 + bid], seq);
    } else {
        if (tid == 0) { xgmi_signal_uc64(&p1_flags[kU64Data0 + bid], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data0 + bid], seq); }
    }
    __syncthreads();
    {
        const bool lt1 = (lt_mask & 1u) != 0u;
        if (!HAS_LATENT || tid < 384) {
            float pv[8]; load_f32_8_glc(local_b0, ring_base, tid, pv);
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
            if (tid == 0) xgmi_signal_uc64(&p2_flags[kU64Data1 + bid], seq);
            prefetch_wide_epilogue_3072<HAS_LATENT>(bid, tid, single_stream, streams_in, do_read1, norm_w1, do_read2, norm_w2, do_lat_norm, latent_norm_w, si_reg, nw1_reg, nw2_reg, lnw_reg);
            if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data1 + bid], seq);
        } else {
            if (tid == 0) { xgmi_signal_uc64(&p2_flags[kU64Data1 + bid], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data1 + bid], seq); }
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
        if (tid == 0) xgmi_signal_uc64(&p3_flags[kU64Data2 + bid], seq);
        prefetch_wide_epilogue_3072<HAS_LATENT>(bid, tid, single_stream, streams_in, do_read1, norm_w1, do_read2, norm_w2, do_lat_norm, latent_norm_w, si_reg, nw1_reg, nw2_reg, lnw_reg);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data2 + bid], seq);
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

    fused_wide_epilogue_3072<HAS_LATENT>(
        v_main, v_lat, bid, tid, single_stream, (extra_before_ar == 0 && extra_bf16 != nullptr), extra_bf16,
        si_reg, nw1_reg, nw2_reg, lnw_reg, write_logit, retention_logit, streams_out,
        do_read1, read_logit1, out1_bf16, do_read2, read_logit2, out2_bf16,
        do_lat_norm, latent_out_bf16, max_forget, eps, s_wave1, s_wave2);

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

// 1-CTA/token TP=4 Direct-Link Tree Wide AR (T <= 64, #171 2x BF16 Hop-0, Hub signals Leaf BEFORE epilogue!)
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
    __shared__ uint64_t s_seq;
    __shared__ float s_wave1[6], s_wave2[6];
    const int bid = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int tid = int(threadIdx.x);
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    float v_main[8], v_lat[12], lnw_reg[12];
    uint4 raw_bf16 = make_uint4(0u, 0u, 0u, 0u);
    if (!HAS_LATENT || tid < 384) {
        if constexpr (BF16_HOP0 && !IS_HUB) {
            raw_bf16 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + int64_t(bid) * 3072LL)[tid];
        } else {
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(bid) * 3072LL, tid, v_main);
        }
    } else if constexpr (HAS_LATENT) {
        load_latent_12_f32(latent_partial_f32, int64_t(bid) * 768LL, tid - 384, v_lat);
    }

    __syncthreads();
    const uint64_t seq = s_seq;
    const int64_t ring_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid) * ring_dim;

    const bool single_stream = (write_logit == nullptr && retention_logit == nullptr);
    const bool do_read1      = (norm_w1 != nullptr && out1_bf16 != nullptr && (single_stream || read_logit1 != nullptr));
    const bool do_read2      = (norm_w2 != nullptr && out2_bf16 != nullptr && (single_stream || read_logit2 != nullptr));
    const bool do_lat_norm   = HAS_LATENT && (latent_norm_w != nullptr && latent_out_bf16 != nullptr);
    uint4 si_reg[3], nw1_reg = make_uint4(0, 0, 0, 0), nw2_reg = make_uint4(0, 0, 0, 0);

    if constexpr (!IS_HUB) {
        if (!HAS_LATENT || tid < 384) {
            if constexpr (BF16_HOP0) glc_slc_store_u4(reinterpret_cast<uint4*>(p1_b0 + ring_base) + tid, raw_bf16);
            else store_f32_8_uc(p1_b0, ring_base, tid, v_main);
        } else if constexpr (HAS_LATENT) {
            store_f32_12_uc(p1_b0, ring_base + 3072LL, tid - 384, v_lat);
        }
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data0 + bid], seq);
        prefetch_wide_epilogue_3072<HAS_LATENT>(bid, tid, single_stream, streams_in, do_read1, norm_w1, do_read2, norm_w2, do_lat_norm, latent_norm_w, si_reg, nw1_reg, nw2_reg, lnw_reg);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data2 + bid], seq);
        __syncthreads();
        if (!HAS_LATENT || tid < 384) load_f32_8_glc(local_b2, ring_base, tid, v_main);
        else if constexpr (HAS_LATENT) load_f32_12_glc(local_b2, ring_base + 3072LL, tid - 384, v_lat);
    } else {
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data0 + bid], seq);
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
        if (tid == 0) xgmi_signal_uc64(&p2_flags[kU64Data1 + bid], seq);
        prefetch_wide_epilogue_3072<HAS_LATENT>(bid, tid, single_stream, streams_in, do_read1, norm_w1, do_read2, norm_w2, do_lat_norm, latent_norm_w, si_reg, nw1_reg, nw2_reg, lnw_reg);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data1 + bid], seq);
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
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data2 + bid], seq);
    }

    fused_wide_epilogue_3072<HAS_LATENT>(
        v_main, v_lat, bid, tid, single_stream, (extra_before_ar == 0 && extra_bf16 != nullptr), extra_bf16,
        si_reg, nw1_reg, nw2_reg, lnw_reg, write_logit, retention_logit, streams_out,
        do_read1, read_logit1, out1_bf16, do_read2, read_logit2, out2_bf16,
        do_lat_norm, latent_out_bf16, max_forget, eps, s_wave1, s_wave2);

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

// Prefill Wide AR (T > 64, chunked by tokens to stay inside b0/b1/b2!)
template <int TP_SIZE, bool HAS_LATENT>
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
    __shared__ uint64_t s_seq;
    __shared__ float s_wave1[6], s_wave2[6];
    const int bid = int(blockIdx.x), tid = int(threadIdx.x), nctas = int(gridDim.x);
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq = s_seq;

    xgmi_pf_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq, static_cast<uint32_t>(nctas));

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

    // Hop 0 -> p1_b0
    for (int lt = t_lo; lt < t_hi; ++lt) {
        const int t = tok_off + lt;
        if (!HAS_LATENT || tid < 384) {
            float v[8]; load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * 3072LL, tid, v);
            store_f32_8_uc(p1_b0, int64_t(lt) * stride_f, tid, v);
        } else if constexpr (HAS_LATENT) {
            float l[12]; load_latent_12_f32(latent_partial_f32, int64_t(t) * 768LL, tid - 384, l);
            store_f32_12_uc(p1_b0, int64_t(lt) * stride_f + 3072LL, tid - 384, l);
        }
    }
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, seq, 1ULL, static_cast<uint32_t>(nctas));

    if constexpr (TP_SIZE >= 4) {
        for (int lt = t_lo; lt < t_hi; ++lt) {
            const int t = tok_off + lt;
            if (!HAS_LATENT || tid < 384) {
                float v[8], p[8];
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * 3072LL, tid, v);
                load_f32_8_glc(local_b0, int64_t(lt) * stride_f, tid, p);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt1);
                store_f32_8_uc(p2_b1, int64_t(lt) * stride_f, tid, v);
                store_f32_8_uc(local_b0, int64_t(lt) * stride_f, tid, v);
            } else if constexpr (HAS_LATENT) {
                float l[12], p[12];
                load_latent_12_f32(latent_partial_f32, int64_t(t) * 768LL, tid - 384, l);
                load_f32_12_glc(local_b0, int64_t(lt) * stride_f + 3072LL, tid - 384, p);
                #pragma unroll
                for (int i = 0; i < 12; ++i) l[i] = det_add(l[i], p[i], lt1);
                store_f32_12_uc(p2_b1, int64_t(lt) * stride_f + 3072LL, tid - 384, l);
                store_f32_12_uc(local_b0, int64_t(lt) * stride_f + 3072LL, tid - 384, l);
            }
        }
        xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, seq, 2ULL, static_cast<uint32_t>(nctas));
    }

    if constexpr (TP_SIZE >= 8) {
        for (int lt = t_lo; lt < t_hi; ++lt) {
            if (!HAS_LATENT || tid < 384) {
                float v[8], p[8];
                load_f32_8_glc(local_b0, int64_t(lt) * stride_f, tid, v);
                load_f32_8_glc(local_b1, int64_t(lt) * stride_f, tid, p);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt2);
                store_f32_8_uc(p3_b2, int64_t(lt) * stride_f, tid, v);
                store_f32_8_uc(local_b1, int64_t(lt) * stride_f, tid, v);
            } else if constexpr (HAS_LATENT) {
                float l[12], p[12];
                load_f32_12_glc(local_b0, int64_t(lt) * stride_f + 3072LL, tid - 384, l);
                load_f32_12_glc(local_b1, int64_t(lt) * stride_f + 3072LL, tid - 384, p);
                #pragma unroll
                for (int i = 0; i < 12; ++i) l[i] = det_add(l[i], p[i], lt2);
                store_f32_12_uc(p3_b2, int64_t(lt) * stride_f + 3072LL, tid - 384, l);
                store_f32_12_uc(local_b1, int64_t(lt) * stride_f + 3072LL, tid - 384, l);
            }
        }
        xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, seq, 3ULL, static_cast<uint32_t>(nctas));
    }

    for (int lt = t_lo; lt < t_hi; ++lt) {
        const int t = tok_off + lt;
        float v_main[8], v_lat[12], lnw_reg[12];
        uint4 si_reg[3], nw1_reg = make_uint4(0, 0, 0, 0), nw2_reg = make_uint4(0, 0, 0, 0);
        if (!HAS_LATENT || tid < 384) {
            float p[8];
            if constexpr (TP_SIZE == 2) {
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * 3072LL, tid, v_main);
                load_f32_8_glc(local_b0, int64_t(lt) * stride_f, tid, p);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v_main[i] = det_add(v_main[i], p[i], lt1);
            } else if constexpr (TP_SIZE == 4) {
                load_f32_8_glc(local_b0, int64_t(lt) * stride_f, tid, v_main);
                load_f32_8_glc(local_b1, int64_t(lt) * stride_f, tid, p);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v_main[i] = det_add(v_main[i], p[i], lt2);
            } else {
                load_f32_8_glc(local_b1, int64_t(lt) * stride_f, tid, v_main);
                load_f32_8_glc(local_b2, int64_t(lt) * stride_f, tid, p);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v_main[i] = det_add(v_main[i], p[i], lt3);
            }
        } else if constexpr (HAS_LATENT) {
            float p[12];
            if constexpr (TP_SIZE == 2) {
                load_latent_12_f32(latent_partial_f32, int64_t(t) * 768LL, tid - 384, v_lat);
                load_f32_12_glc(local_b0, int64_t(lt) * stride_f + 3072LL, tid - 384, p);
                #pragma unroll
                for (int i = 0; i < 12; ++i) v_lat[i] = det_add(v_lat[i], p[i], lt1);
            } else if constexpr (TP_SIZE == 4) {
                load_f32_12_glc(local_b0, int64_t(lt) * stride_f + 3072LL, tid - 384, v_lat);
                load_f32_12_glc(local_b1, int64_t(lt) * stride_f + 3072LL, tid - 384, p);
                #pragma unroll
                for (int i = 0; i < 12; ++i) v_lat[i] = det_add(v_lat[i], p[i], lt2);
            } else {
                load_f32_12_glc(local_b1, int64_t(lt) * stride_f + 3072LL, tid - 384, v_lat);
                load_f32_12_glc(local_b2, int64_t(lt) * stride_f + 3072LL, tid - 384, p);
                #pragma unroll
                for (int i = 0; i < 12; ++i) v_lat[i] = det_add(v_lat[i], p[i], lt3);
            }
        }
        prefetch_wide_epilogue_3072<HAS_LATENT>(t, tid, single_stream, streams_in, do_read1, norm_w1, do_read2, norm_w2, do_lat_norm, latent_norm_w, si_reg, nw1_reg, nw2_reg, lnw_reg);
        fused_wide_epilogue_3072<HAS_LATENT>(
            v_main, v_lat, t, tid, single_stream, (extra_before_ar == 0 && extra_bf16 != nullptr), extra_bf16,
            si_reg, nw1_reg, nw2_reg, lnw_reg, write_logit, retention_logit, streams_out,
            do_read1, read_logit1, out1_bf16, do_read2, read_logit2, out2_bf16,
            do_lat_norm, latent_out_bf16, max_forget, eps, s_wave1, s_wave2);
        __syncthreads();
    }

    xgmi_pf_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq, static_cast<uint32_t>(nctas));
}

// TP=4 Direct-Link Tree Prefill Wide AR (100% 1-hop xGMI! Zero 3-hop indirect links! Supports #173 MTP single-stream!)
template <bool HAS_LATENT, bool IS_HUB>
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

    xgmi_pf_entry_barrier<4>(local_flags, p1_flags, p2_flags, local_flags, seq, static_cast<uint32_t>(nctas));

    if constexpr (!IS_HUB) {
        // Leaf -> Hub over 200 GB/s intra-card xGMI
        for (int lt = t_lo; lt < t_hi; ++lt) {
            const int t = tok_off + lt;
            const int64_t buf_base = int64_t(lt) * stride_f;
            if (!HAS_LATENT || tid < 384) {
                float v[8];
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * 3072LL, tid, v);
                store_f32_8_uc(p1_b0, buf_base, tid, v);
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

        // Hub sums (self + leaf) and sends to peer Hub over 100 GB/s direct 1-hop xGMI
        for (int lt = t_lo; lt < t_hi; ++lt) {
            const int t = tok_off + lt;
            const int64_t buf_base = int64_t(lt) * stride_f;
            if (!HAS_LATENT || tid < 384) {
                float v[8], p[8];
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * 3072LL, tid, v);
                load_f32_8_glc(local_b0, buf_base, tid, p);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt1);
                store_f32_8_uc(p2_b1, buf_base, tid, v);
            } else if constexpr (HAS_LATENT) {
                float l[12], p[12];
                load_latent_12_f32(latent_partial_f32, int64_t(t) * 768LL, tid - 384, l);
                load_f32_12_glc(local_b0, buf_base + 3072LL, tid - 384, p);
                #pragma unroll
                for (int i = 0; i < 12; ++i) l[i] = det_add(l[i], p[i], lt1);
                store_f32_12_uc(p2_b1, buf_base + 3072LL, tid - 384, l);
            }
        }
        xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, seq, 2ULL, static_cast<uint32_t>(nctas));

        // Hub completes 4-GPU sum, sends back to Leaf over 200 GB/s intra-card xGMI, and runs epilogue
        for (int lt = t_lo; lt < t_hi; ++lt) {
            const int t = tok_off + lt;
            const int64_t buf_base = int64_t(lt) * stride_f;
            float v_main[8], v_lat[12];
            uint4 si_reg[3];
            if (!HAS_LATENT || tid < 384) {
                load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, int64_t(t) * 3072LL, tid, v_main);
                float p0[8], p1[8];
                load_f32_8_glc(local_b0, buf_base, tid, p0);
                load_f32_8_glc(local_b1, buf_base, tid, p1);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v_main[i] = det_add(det_add(v_main[i], p0[i], lt1), p1[i], lt2);
                store_f32_8_uc(p1_b2, buf_base, tid, v_main);
                if (single_stream) {
                    si_reg[0] = streams_in[int64_t(t) * 384LL + tid];
                } else {
                    const uint4* sb = streams_in + int64_t(t) * (3LL * 384LL);
                    si_reg[0] = sb[0 * 384 + tid];
                    si_reg[1] = sb[1 * 384 + tid];
                    si_reg[2] = sb[2 * 384 + tid];
                }
            } else if constexpr (HAS_LATENT) {
                load_latent_12_f32(latent_partial_f32, int64_t(t) * 768LL, tid - 384, v_lat);
                float p0[12], p1[12];
                load_f32_12_glc(local_b0, buf_base + 3072LL, tid - 384, p0);
                load_f32_12_glc(local_b1, buf_base + 3072LL, tid - 384, p1);
                #pragma unroll
                for (int i = 0; i < 12; ++i) v_lat[i] = det_add(det_add(v_lat[i], p0[i], lt1), p1[i], lt2);
                store_f32_12_uc(p1_b2, buf_base + 3072LL, tid - 384, v_lat);
            }
            fused_wide_epilogue_3072<HAS_LATENT>(
                v_main, v_lat, t, tid, single_stream, (extra_before_ar == 0 && extra_bf16 != nullptr), extra_bf16,
                si_reg, nw1_reg, nw2_reg, lnw_reg, write_logit, retention_logit, streams_out,
                do_read1, read_logit1, out1_bf16, do_read2, read_logit2, out2_bf16,
                do_lat_norm, latent_out_bf16, max_forget, eps, s_wave1, s_wave2);
            if (do_read1 || do_read2) __syncthreads();
        }
        xgmi_pf_signal_only(local_flags, p1_flags, kU64PfData2, seq, 3ULL, static_cast<uint32_t>(nctas));
    }

    xgmi_pf_exit_barrier<4>(local_flags, p1_flags, p2_flags, local_flags, seq_counter_dev, seq, static_cast<uint32_t>(nctas));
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
    const uint4 h_in_reg[4], const float iw_reg[4], const uint4 nw_reg[4],
    float eps, float s_wave4[16]
) {
    if (y_out_bf16 != nullptr) {
        reinterpret_cast<uint4*>(y_out_bf16 + int64_t(t) * 2048LL)[tid] = pack_f32_to_u4_bf16(y);
    }
    if (do_hc) {
        uint4* ho = reinterpret_cast<uint4*>(h_out_bf16 + int64_t(t) * 8192LL);
        uint4 h_next_u4[4];
        const int wave = tid >> 6, lane = tid & 63;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float hf[8], hn[8];
            unpack_u4_bf16_to_f32(h_in_reg[s], hf);
            const float w_inj = iw_reg[s];
            #pragma unroll
            for (int i = 0; i < 8; ++i) hn[i] = fmaf(y[i], w_inj, hf[i]);
            h_next_u4[s] = pack_f32_to_u4_bf16(hn);
            ho[s * 256 + tid] = h_next_u4[s];
            if (do_norm) {
                float xb[8], sq = 0.0f;
                unpack_u4_bf16_to_f32(h_next_u4[s], xb);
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
                unpack_u4_bf16_to_f32(h_next_u4[s], xb);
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
    const float* pf = static_cast<const float*>(partial_in);
    const uint16_t* pb = static_cast<const uint16_t*>(partial_in);
    const uint16_t* sh = static_cast<const uint16_t*>(shared_in_bf16);
    const bool do_hc   = (h_in_bf16 != nullptr && h_out_bf16 != nullptr && inj_w_f32 != nullptr);
    const bool do_norm = do_hc && (h_norm_out_bf16 != nullptr && next_hc_norm_w != nullptr);
    const int64_t base = int64_t(t) * H;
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

template <int TP_SIZE, bool SINGLE_TOK>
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
    __shared__ uint64_t s_seq;
    __shared__ float s_wave4[16];
    const int bid = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int tid = int(threadIdx.x);
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    float v[8];
    load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(bid) * 2048LL, tid, v);
    __syncthreads();
    const uint64_t seq = s_seq;
    const int64_t ring_base = int64_t(seq & 7ULL) * (kRingMaxToks * ring_dim) + int64_t(bid) * ring_dim;
    const bool do_hc   = (h_in_bf16 != nullptr && h_out_bf16 != nullptr && inj_w_f32 != nullptr);
    const bool do_norm = do_hc && (h_norm_out_bf16 != nullptr && next_hc_norm_w != nullptr);
    uint4 hi_r[4], nw_r[4]; float iw_r[4];

    store_f32_8_uc(p1_b0, ring_base, tid, v);
    wave_drain_vmcnt();
    __syncthreads();
    if constexpr (TP_SIZE == 2) {
        if (tid == 0) xgmi_signal_uc64(&p1_flags[kU64Data0 + bid], seq);
        prefetch_hc_epilogue_2048(bid, tid, do_hc, do_norm, h_in_bf16, inj_w_f32, next_hc_norm_w, hi_r, iw_r, nw_r);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data0 + bid], seq);
    } else {
        if (tid == 0) { xgmi_signal_uc64(&p1_flags[kU64Data0 + bid], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data0 + bid], seq); }
    }
    __syncthreads();
    {
        float pv[8]; load_f32_8_glc(local_b0, ring_base, tid, pv);
        const bool lt1 = (lt_mask & 1u) != 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], pv[i], lt1);
    }
    if constexpr (TP_SIZE >= 4) {
        store_f32_8_uc(p2_b1, ring_base, tid, v);
        wave_drain_vmcnt();
        __syncthreads();
        if constexpr (TP_SIZE == 4) {
            if (tid == 0) xgmi_signal_uc64(&p2_flags[kU64Data1 + bid], seq);
            prefetch_hc_epilogue_2048(bid, tid, do_hc, do_norm, h_in_bf16, inj_w_f32, next_hc_norm_w, hi_r, iw_r, nw_r);
            if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data1 + bid], seq);
        } else {
            if (tid == 0) { xgmi_signal_uc64(&p2_flags[kU64Data1 + bid], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data1 + bid], seq); }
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
        if (tid == 0) xgmi_signal_uc64(&p3_flags[kU64Data2 + bid], seq);
        prefetch_hc_epilogue_2048(bid, tid, do_hc, do_norm, h_in_bf16, inj_w_f32, next_hc_norm_w, hi_r, iw_r, nw_r);
        if (tid == 0) xgmi_wait_ge_uc64(&local_flags[kU64Data2 + bid], seq);
        __syncthreads();
        float pv[8]; load_f32_8_glc(local_b2, ring_base, tid, pv);
        const bool lt3 = (lt_mask & 4u) != 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], pv[i], lt3);
    }

    fused_hc_epilogue_2048(v, bid, tid, do_hc, do_norm, y_out_bf16, h_out_bf16, h_norm_out_bf16, hi_r, iw_r, nw_r, eps, s_wave4);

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
    __shared__ uint64_t s_seq;
    __shared__ float s_wave4[16];
    const int bid = int(blockIdx.x), tid = int(threadIdx.x), nctas = int(gridDim.x);
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    __syncthreads();
    const uint64_t seq = s_seq;

    xgmi_pf_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq, static_cast<uint32_t>(nctas));

    const int t_lo = int((int64_t(bid) * chunk_toks) / nctas);
    const int t_hi = int((int64_t(bid + 1) * chunk_toks) / nctas);
    const bool lt1 = (lt_mask & 1u) != 0u, lt2 = (lt_mask & 2u) != 0u, lt3 = (lt_mask & 4u) != 0u;
    const bool do_hc   = (h_in_bf16 != nullptr && h_out_bf16 != nullptr && inj_w_f32 != nullptr);
    const bool do_norm = do_hc && (h_norm_out_bf16 != nullptr && next_hc_norm_w != nullptr);

    for (int lt = t_lo; lt < t_hi; ++lt) {
        float v[8];
        load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(tok_off + lt) * 2048LL, tid, v);
        store_f32_8_uc(p1_b0, int64_t(lt) * 2048LL, tid, v);
    }
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, seq, 1ULL, static_cast<uint32_t>(nctas));

    if constexpr (TP_SIZE >= 4) {
        for (int lt = t_lo; lt < t_hi; ++lt) {
            float v[8], p[8];
            load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(tok_off + lt) * 2048LL, tid, v);
            load_f32_8_glc(local_b0, int64_t(lt) * 2048LL, tid, p);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt1);
            store_f32_8_uc(p2_b1, int64_t(lt) * 2048LL, tid, v);
            store_f32_8_uc(local_b0, int64_t(lt) * 2048LL, tid, v);
        }
        xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, seq, 2ULL, static_cast<uint32_t>(nctas));
    }
    if constexpr (TP_SIZE >= 8) {
        for (int lt = t_lo; lt < t_hi; ++lt) {
            float v[8], p[8];
            load_f32_8_glc(local_b0, int64_t(lt) * 2048LL, tid, v);
            load_f32_8_glc(local_b1, int64_t(lt) * 2048LL, tid, p);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt2);
            store_f32_8_uc(p3_b2, int64_t(lt) * 2048LL, tid, v);
            store_f32_8_uc(local_b1, int64_t(lt) * 2048LL, tid, v);
        }
        xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, seq, 3ULL, static_cast<uint32_t>(nctas));
    }

    for (int lt = t_lo; lt < t_hi; ++lt) {
        const int t = tok_off + lt;
        float v[8], p[8];
        if constexpr (TP_SIZE == 2) {
            load_local_8(partial_in, in_is_f32, shared_in_bf16, 1, int64_t(t) * 2048LL, tid, v);
            load_f32_8_glc(local_b0, int64_t(lt) * 2048LL, tid, p);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt1);
        } else if constexpr (TP_SIZE == 4) {
            load_f32_8_glc(local_b0, int64_t(lt) * 2048LL, tid, v);
            load_f32_8_glc(local_b1, int64_t(lt) * 2048LL, tid, p);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt2);
        } else {
            load_f32_8_glc(local_b1, int64_t(lt) * 2048LL, tid, v);
            load_f32_8_glc(local_b2, int64_t(lt) * 2048LL, tid, p);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = det_add(v[i], p[i], lt3);
        }
        uint4 hi_r[4], nw_r[4]; float iw_r[4];
        prefetch_hc_epilogue_2048(t, tid, do_hc, do_norm, h_in_bf16, inj_w_f32, next_hc_norm_w, hi_r, iw_r, nw_r);
        fused_hc_epilogue_2048(v, t, tid, do_hc, do_norm, y_out_bf16, h_out_bf16, h_norm_out_bf16, hi_r, iw_r, nw_r, eps, s_wave4);
        __syncthreads();
    }

    xgmi_pf_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq, static_cast<uint32_t>(nctas));
}

// ============================================================================
// 8. Fused xGMI AR + 4-Stream DSV4.1 mHC Post + Collapse + RMSNorm + Aux Mean
// ============================================================================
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
    constexpr int H8 = 640;
    const float* pm = post_mix + int64_t(t) * 4;
    const float* cm = comb_mix + int64_t(t) * 16;
    const float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
    const float c00 = cm[0], c01 = cm[4], c02 = cm[8],  c03 = cm[12];
    const float c10 = cm[1], c11 = cm[5], c12 = cm[9],  c13 = cm[13];
    const float c20 = cm[2], c21 = cm[6], c22 = cm[10], c23 = cm[14];
    const float c30 = cm[3], c31 = cm[7], c32 = cm[11], c33 = cm[15];

    const uint4* r_base = res_in_4h + int64_t(t) * (4LL * H8);
    float f0[8], f1[8], f2[8], f3[8];
    unpack_u4_bf16_to_f32(r_base[0 * H8 + tid], f0);
    unpack_u4_bf16_to_f32(r_base[1 * H8 + tid], f1);
    unpack_u4_bf16_to_f32(r_base[2 * H8 + tid], f2);
    unpack_u4_bf16_to_f32(r_base[3 * H8 + tid], f3);

    const bool do_norm = (pre_mix != nullptr && norm_w != nullptr && out_normed != nullptr);
    const bool do_aux  = (aux_staging != nullptr && aux_slot >= 0 && aux_slot < 3);
    float pr0 = 0.0f, pr1 = 0.0f, pr2 = 0.0f, pr3 = 0.0f;
    if (do_norm) {
        const float* pr = pre_mix + int64_t(t) * 4;
        pr0 = pr[0]; pr1 = pr[1]; pr2 = pr[2]; pr3 = pr[3];
    }

    float g0[8], g1[8], g2[8], g3[8], aux_v[8], col_v[8];
    float local_sq = 0.0f;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const float xt = bf16_to_f32(f32_to_bf16_rne(v[m]));
        const float b0 = bf16_to_f32(f32_to_bf16_rne(p0 * xt + c00 * f0[m] + c01 * f1[m] + c02 * f2[m] + c03 * f3[m]));
        const float b1 = bf16_to_f32(f32_to_bf16_rne(p1 * xt + c10 * f0[m] + c11 * f1[m] + c12 * f2[m] + c13 * f3[m]));
        const float b2 = bf16_to_f32(f32_to_bf16_rne(p2 * xt + c20 * f0[m] + c21 * f1[m] + c22 * f2[m] + c23 * f3[m]));
        const float b3 = bf16_to_f32(f32_to_bf16_rne(p3 * xt + c30 * f0[m] + c31 * f1[m] + c32 * f2[m] + c33 * f3[m]));
        g0[m] = b0; g1[m] = b1; g2[m] = b2; g3[m] = b3;
        if (do_aux) aux_v[m] = 0.25f * (b0 + b1 + b2 + b3);
        if (do_norm) {
            const float col = bf16_to_f32(f32_to_bf16_rne(pr0 * b0 + pr1 * b1 + pr2 * b2 + pr3 * b3));
            col_v[m] = col;
            local_sq += col * col;
        }
    }

    uint4* o_base = res_out_4h + int64_t(t) * (4LL * H8);
    o_base[0 * H8 + tid] = pack_f32_to_u4_bf16(g0);
    o_base[1 * H8 + tid] = pack_f32_to_u4_bf16(g1);
    o_base[2 * H8 + tid] = pack_f32_to_u4_bf16(g2);
    o_base[3 * H8 + tid] = pack_f32_to_u4_bf16(g3);
    if (do_aux) {
        aux_staging[(int64_t(t) * 3 + aux_slot) * H8 + tid] = pack_f32_to_u4_bf16(aux_v);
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
        unpack_u4_bf16_to_f32(norm_w[tid], nw);
        #pragma unroll
        for (int m = 0; m < 8; ++m) out_v[m] = (col_v[m] * rstd) * nw[m];
        out_normed[int64_t(t) * H8 + tid] = pack_f32_to_u4_bf16(out_v);
    }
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

template <int TP_SIZE, bool SINGLE_TOK>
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
    __shared__ uint64_t s_seq;
    __shared__ float s_sum[10];
    const int bid = SINGLE_TOK ? 0 : int(blockIdx.x);
    const int tid = int(threadIdx.x);
    if (tid == 0) s_seq = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;

    float v[8];
    load_local_8(partial_in, in_is_f32, extra_in_bf16, 1, int64_t(bid) * 5120LL, tid, v);
    __syncthreads();
    const uint64_t seq = s_seq;
    // 2x bandwidth optimization: BF16 uint4 xGMI transport (16 B/thread instead of 32 B/thread!)
    // Exact deterministic det_add in identical tree order across all TP ranks -> 100% bit-exact!
    const int64_t ring_base_u4 = int64_t(seq & 7ULL) * (kRingMaxToks * (ring_dim >> 3)) +
                                 int64_t(bid) * (ring_dim >> 3);
    uint4* const lb0_u4 = reinterpret_cast<uint4*>(local_b0) + ring_base_u4;
    uint4* const pb0_u4 = reinterpret_cast<uint4*>(p1_b0)    + ring_base_u4;
    uint4* const lb1_u4 = reinterpret_cast<uint4*>(local_b1) + ring_base_u4;
    uint4* const pb1_u4 = reinterpret_cast<uint4*>(p2_b1)    + ring_base_u4;
    uint4* const lb2_u4 = reinterpret_cast<uint4*>(local_b2) + ring_base_u4;
    uint4* const pb2_u4 = reinterpret_cast<uint4*>(p3_b2)    + ring_base_u4;

    uint4 cv = pack_f32_to_u4_bf16(v);
    glc_slc_store_u4(pb0_u4 + tid, cv);
    wave_drain_vmcnt();
    __syncthreads();
    if (tid == 0) { xgmi_signal_uc64(&p1_flags[kU64Data0 + bid], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data0 + bid], seq); }
    __syncthreads();
    {
        float mv[8], pv[8];
        unpack_u4_bf16_to_f32(cv, mv);
        unpack_u4_bf16_to_f32(glc_load_u4(lb0_u4 + tid), pv);
        const bool lt1 = (lt_mask & 1u) != 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = det_add(mv[i], pv[i], lt1);
    }
    if constexpr (TP_SIZE >= 4) {
        cv = pack_f32_to_u4_bf16(v);
        glc_slc_store_u4(pb1_u4 + tid, cv);
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) { xgmi_signal_uc64(&p2_flags[kU64Data1 + bid], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data1 + bid], seq); }
        __syncthreads();
        float mv[8], pv[8];
        unpack_u4_bf16_to_f32(cv, mv);
        unpack_u4_bf16_to_f32(glc_load_u4(lb1_u4 + tid), pv);
        const bool lt2 = (lt_mask & 2u) != 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = det_add(mv[i], pv[i], lt2);
    }
    if constexpr (TP_SIZE >= 8) {
        cv = pack_f32_to_u4_bf16(v);
        glc_slc_store_u4(pb2_u4 + tid, cv);
        wave_drain_vmcnt();
        __syncthreads();
        if (tid == 0) { xgmi_signal_uc64(&p3_flags[kU64Data2 + bid], seq); xgmi_wait_ge_uc64(&local_flags[kU64Data2 + bid], seq); }
        __syncthreads();
        float mv[8], pv[8];
        unpack_u4_bf16_to_f32(cv, mv);
        unpack_u4_bf16_to_f32(glc_load_u4(lb2_u4 + tid), pv);
        const bool lt3 = (lt_mask & 4u) != 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = det_add(mv[i], pv[i], lt3);
    }

    fused_mhc_epilogue_5120(v, bid, tid, res_in_4h, post_mix, comb_mix, pre_mix, norm_w,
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

    xgmi_pf_entry_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq, static_cast<uint32_t>(nctas));

    const int t_lo = int((int64_t(bid) * chunk_toks) / nctas);
    const int t_hi = int((int64_t(bid + 1) * chunk_toks) / nctas);
    const bool lt1 = (lt_mask & 1u) != 0u, lt2 = (lt_mask & 2u) != 0u, lt3 = (lt_mask & 4u) != 0u;

    for (int lt = t_lo; lt < t_hi; ++lt) {
        float v[8];
        load_local_8(partial_in, in_is_f32, extra_in_bf16, 1, int64_t(tok_off + lt) * 5120LL, tid, v);
        store_f32_8_uc(p1_b0, int64_t(lt) * 5120LL, tid, v);
    }
    xgmi_pf_hop_barrier(local_flags, p1_flags, kU64PfData0, seq, 1ULL, static_cast<uint32_t>(nctas));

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
        xgmi_pf_hop_barrier(local_flags, p2_flags, kU64PfData1, seq, 2ULL, static_cast<uint32_t>(nctas));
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
        xgmi_pf_hop_barrier(local_flags, p3_flags, kU64PfData2, seq, 3ULL, static_cast<uint32_t>(nctas));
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

    xgmi_pf_exit_barrier<TP_SIZE>(local_flags, p1_flags, p2_flags, p3_flags, seq_counter_dev, seq, static_cast<uint32_t>(nctas));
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

} // namespace sybila_xgmi

// ============================================================================
// C ABI Entry Points (include/sybila/ops.h Section A1)
// ============================================================================
namespace sybila::kernels::cdna {

void sybila_xgmi_barrier(const SybilaXgmiPeers* peers, hipStream_t stream) {
    if (!sybila_xgmi::host_valid_peers(peers)) return;
    const int32_t tp = peers->tp_size, r = peers->rank, p1 = peers->peer1;
    const int32_t p2 = (tp >= 4) ? peers->peer2 : r;
    const int32_t p3 = (tp >= 8) ? peers->peer3 : r;
    if (tp == 2)      sybila_xgmi::xgmi_barrier_kernel<2><<<1, 64, 0, stream>>>(peers->flags[r], peers->flags[p1], peers->flags[p2], peers->flags[p3]);
    else if (tp == 4) sybila_xgmi::xgmi_barrier_kernel<4><<<1, 64, 0, stream>>>(peers->flags[r], peers->flags[p1], peers->flags[p2], peers->flags[p3]);
    else              sybila_xgmi::xgmi_barrier_kernel<8><<<1, 64, 0, stream>>>(peers->flags[r], peers->flags[p1], peers->flags[p2], peers->flags[p3]);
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
    if (tp <= 1) {
        const int64_t total = int64_t(num_tokens) * dim;
        sybila_xgmi::allreduce_tp1_generic_kernel<<<dim3(static_cast<unsigned>((total + 255) / 256)), 256, 0, stream>>>(
            partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), static_cast<uint16_t*>(out_bf16), total);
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

    // Fast 1-CTA/token Ring Path (T <= 64 && dim <= ring_dim && ring_rows >= 512)
    if (num_tokens <= sybila_xgmi::kRingMaxToks && dim <= ring_dim && sybila_xgmi::host_ring_decode_ok(peers)) {
        if (dim == 768) {
            #define L_AR768(TP, ST) sybila_xgmi::xgmi_ar_decode_768_kernel<TP, ST><<<num_tokens, 64, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, ring_dim, \
                partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<uint16_t*>(out_bf16))
            if (tp == 2)      { if (num_tokens == 1) L_AR768(2, true); else L_AR768(2, false); }
            else if (tp == 4) { if (num_tokens == 1) L_AR768(4, true); else L_AR768(4, false); }
            else              { if (num_tokens == 1) L_AR768(8, true); else L_AR768(8, false); }
            #undef L_AR768
            return;
        }
        if ((dim & 7) == 0 && dim <= 5120) {
            const int tree4_hub = (tp == 4) ? sybila_xgmi::detect_tp4_tree_hub_parity(peers) : -1;
            const bool bf16_h0  = (num_tokens >= 16) && (in_is_f32 == 0) && (extra_before_ar == 0 || extra_bf16 == nullptr);
            if (tree4_hub >= 0 && (dim == 2048 || dim == 3072 || dim == 5120)) {
                float* p1b2 = static_cast<float*>(peers->b2[p1]);
                const bool is_hub = ((r & 1) == tree4_hub);
                #define L_T4(ST, BT, HUB, BH0) sybila_xgmi::xgmi_ar_decode_tree4_vec_kernel<ST, BT, HUB, BH0><<<num_tokens, BT, 0, stream>>>( \
                    lb0, lb1, lb2, pb0, pb1, p1b2, lfl, p1fl, p2fl, seq_counter_dev, lt, dim, ring_dim, \
                    partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<uint4*>(out_bf16))
                #define D_T4(BT) do { \
                    if (num_tokens == 1) { if (is_hub) L_T4(true, BT, true, false); else L_T4(true, BT, false, false); } \
                    else if (bf16_h0)    { if (is_hub) L_T4(false, BT, true, true); else L_T4(false, BT, false, true); } \
                    else                 { if (is_hub) L_T4(false, BT, true, false); else L_T4(false, BT, false, false); } \
                } while (0)
                if (dim == 2048)      D_T4(256);
                else if (dim == 3072) D_T4(384);
                else                  D_T4(640);
                #undef D_T4
                #undef L_T4
                return;
            }
            #define L_VEC(TP, ST, BT, VP) sybila_xgmi::xgmi_ar_decode_vec_kernel<TP, ST, BT, VP><<<num_tokens, BT, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, dim, ring_dim, \
                partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<uint4*>(out_bf16))
            #define D_VEC(BT) do { \
                if (tp == 2)      { if (num_tokens == 1) L_VEC(2, true, BT, 1); else L_VEC(2, false, BT, 1); } \
                else if (tp == 4) { if (num_tokens == 1) L_VEC(4, true, BT, 1); else L_VEC(4, false, BT, 1); } \
                else              { if (num_tokens == 1) L_VEC(8, true, BT, 1); else L_VEC(8, false, BT, 1); } \
            } while (0)
            if (dim <= 2048)      D_VEC(256);
            else if (dim <= 3072) D_VEC(384);
            else if (dim <= 4096) D_VEC(512);
            else                  D_VEC(640);
            #undef D_VEC
            #undef L_VEC
            return;
        }
        if ((dim & 7) == 0 && dim <= 7168) {
            #define L_VEC2(TP, ST) sybila_xgmi::xgmi_ar_decode_vec_kernel<TP, ST, 448, 2><<<num_tokens, 448, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, dim, ring_dim, \
                partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, static_cast<uint4*>(out_bf16))
            if (tp == 2)      { if (num_tokens == 1) L_VEC2(2, true); else L_VEC2(2, false); }
            else if (tp == 4) { if (num_tokens == 1) L_VEC2(4, true); else L_VEC2(4, false); }
            else              { if (num_tokens == 1) L_VEC2(8, true); else L_VEC2(8, false); }
            #undef L_VEC2
            return;
        }
    }

    // Chunked Prefill / Arbitrary Dim (uses full allocated ring_rows * ring_dim floats!)
    const int64_t total_elems = int64_t(num_tokens) * dim;
    const int64_t max_chunk   = sybila_xgmi::host_ring_rows(peers) * ring_dim;
    if (max_chunk <= 0) return;
    const unsigned grid       = (num_tokens >= 64) ? 64u : 8u;
    for (int64_t off = 0; off < total_elems; off += max_chunk) {
        const int64_t chunk = (total_elems - off < max_chunk) ? (total_elems - off) : max_chunk;
        #define L_PF(TP) sybila_xgmi::xgmi_ar_prefill_chunked_kernel<TP><<<grid, 256, 0, stream>>>( \
            lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, \
            partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, \
            static_cast<uint16_t*>(out_bf16), off, chunk)
        if (tp == 2)      L_PF(2);
        else if (tp == 4) L_PF(4);
        else              L_PF(8);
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
    const int64_t ring_dim = sybila_xgmi::host_ring_dim(peers);
    // Total buffer capacity in BF16 elems = ring_rows * ring_dim * 2;
    // TP=8 Hop 2 holds 4 slices + 8-elem header => max_chunk = (ring_rows * ring_dim) / 2 - 8.
    const int64_t max_chunk = (sybila_xgmi::host_ring_rows(peers) * ring_dim) / 2LL - 8LL;
    if (max_chunk <= 0) return;
    const unsigned grid = (total_elems >= 65536) ? 32u : 8u;

    uint16_t* lb0 = static_cast<uint16_t*>(peers->b0[r]);  uint16_t* lb1 = static_cast<uint16_t*>(peers->b1[r]);  uint16_t* lb2 = static_cast<uint16_t*>(peers->b2[r]);
    uint16_t* pb0 = static_cast<uint16_t*>(peers->b0[p1]); uint16_t* pb1 = static_cast<uint16_t*>(peers->b1[p2]); uint16_t* pb2 = static_cast<uint16_t*>(peers->b2[p3]);
    uint64_t* lfl = peers->flags[r], *p1fl = peers->flags[p1], *p2fl = peers->flags[p2], *p3fl = peers->flags[p3];

    for (int64_t off = 0; off < total_elems; off += max_chunk) {
        const int64_t chunk = (total_elems - off < max_chunk) ? (total_elems - off) : max_chunk;
        #define L_AG(TP) sybila_xgmi::xgmi_allgather_chunked_kernel<TP><<<grid, 256, 0, stream>>>( \
            lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, r, \
            static_cast<const uint16_t*>(src_bf16), static_cast<uint16_t*>(dst_bf16), \
            num_tokens, cols_per_rank, gather_dim, off, chunk)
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

    uint64_t* lb0 = static_cast<uint64_t*>(peers->b0[r]);  uint64_t* lb1 = static_cast<uint64_t*>(peers->b1[r]);  uint64_t* lb2 = static_cast<uint64_t*>(peers->b2[r]);
    uint64_t* pb0 = static_cast<uint64_t*>(peers->b0[p1]); uint64_t* pb1 = static_cast<uint64_t*>(peers->b1[p2]); uint64_t* pb2 = static_cast<uint64_t*>(peers->b2[p3]);
    uint64_t* lfl = peers->flags[r], *p1fl = peers->flags[p1], *p2fl = peers->flags[p2], *p3fl = peers->flags[p3];

    if (num_tokens <= 256 && sybila_xgmi::host_ring_decode_ok(peers) && int64_t(num_tokens) <= ring_slot_u64) {
        const int tree4_hub = (tp == 4) ? sybila_xgmi::detect_tp4_tree_hub_parity(peers) : -1;
        if (tree4_hub >= 0) {
            uint64_t* p1b2 = static_cast<uint64_t*>(peers->b2[p1]);
            if ((r & 1) == tree4_hub) {
                sybila_xgmi::xgmi_argmax_reduce_small_tree4_kernel<true><<<1, 256, 0, stream>>>(
                    lb0, lb1, lb2, pb0, pb1, p1b2, lfl, p1fl, p2fl, seq_counter_dev, ring_slot_u64, local_best_u64, out_token_ids, num_tokens);
            } else {
                sybila_xgmi::xgmi_argmax_reduce_small_tree4_kernel<false><<<1, 256, 0, stream>>>(
                    lb0, lb1, lb2, pb0, pb1, p1b2, lfl, p1fl, p2fl, seq_counter_dev, ring_slot_u64, local_best_u64, out_token_ids, num_tokens);
            }
            return;
        }
        if (tp == 2)      sybila_xgmi::xgmi_argmax_reduce_small_kernel<2><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, ring_slot_u64, local_best_u64, out_token_ids, num_tokens);
        else if (tp == 4) sybila_xgmi::xgmi_argmax_reduce_small_kernel<4><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, ring_slot_u64, local_best_u64, out_token_ids, num_tokens);
        else              sybila_xgmi::xgmi_argmax_reduce_small_kernel<8><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, ring_slot_u64, local_best_u64, out_token_ids, num_tokens);
    } else {
        const int64_t max_toks = (sybila_xgmi::host_ring_rows(peers) * ring_dim) / 2LL;
        if (max_toks <= 0) return;
        const int32_t step = (max_toks > 0x7FFFFFFFLL) ? 0x7FFFFFFF : int32_t(max_toks);
        for (int32_t off = 0; off < num_tokens; off += step) {
            const int32_t chunk = (num_tokens - off < step) ? (num_tokens - off) : step;
            if (tp == 2)      sybila_xgmi::xgmi_argmax_reduce_large_kernel<2><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, local_best_u64 + off, out_token_ids + off, chunk);
            else if (tp == 4) sybila_xgmi::xgmi_argmax_reduce_large_kernel<4><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, local_best_u64 + off, out_token_ids + off, chunk);
            else              sybila_xgmi::xgmi_argmax_reduce_large_kernel<8><<<1, 256, 0, stream>>>(lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, local_best_u64 + off, out_token_ids + off, chunk);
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

        const int tree4_hub = (tp == 4) ? sybila_xgmi::detect_tp4_tree_hub_parity(peers) : -1;
        const int64_t need_dim = has_lat ? 3840LL : 3072LL;

        if (num_tokens <= sybila_xgmi::kRingMaxToks && need_dim <= ring_dim && sybila_xgmi::host_ring_decode_ok(peers)) {
            if (tree4_hub >= 0) {
                float* p1b2 = static_cast<float*>(peers->b2[p1]);
                const bool is_hub  = ((r & 1) == tree4_hub);
                const bool bf16_h0 = (num_tokens >= 16) && (in_is_f32 == 0) && (extra_before_ar == 0 || extra_update_bf16 == nullptr);
                #define L_WT4(ST, HL, HUB, BH0) sybila_xgmi::xgmi_ar_wide_decode_tree4_3072_kernel<ST, HL, HUB, BH0><<<num_tokens, (HL) ? 448 : 384, 0, stream>>>( \
                    lb0, lb1, lb2, pb0, pb1, p1b2, lfl, p1fl, p2fl, seq_counter_dev, lt, ring_dim, \
                    partial_in, in_is_f32, static_cast<const uint16_t*>(extra_update_bf16), extra_before_ar, \
                    latent_partial_f32, static_cast<const uint16_t*>(latent_norm_w_bf16), static_cast<uint16_t*>(latent_norm_out_bf16), \
                    static_cast<const uint4*>(streams_in_bf16), static_cast<const uint16_t*>(write_logit_bf16), \
                    static_cast<const uint16_t*>(retention_logit_bf16), static_cast<uint4*>(streams_out_bf16), \
                    static_cast<const uint16_t*>(next_read_logit1), static_cast<const uint4*>(next_norm_w1), static_cast<uint4*>(next_out1_bf16), \
                    static_cast<const uint16_t*>(next_read_logit2), static_cast<const uint4*>(next_norm_w2), static_cast<uint4*>(next_out2_bf16), \
                    max_forget, eps)
                if (num_tokens == 1) {
                    if (has_lat) { if (is_hub) L_WT4(true, true, true, false);  else L_WT4(true, true, false, false); }
                    else         { if (is_hub) L_WT4(true, false, true, false); else L_WT4(true, false, false, false); }
                } else if (bf16_h0) {
                    if (has_lat) { if (is_hub) L_WT4(false, true, true, true);  else L_WT4(false, true, false, true); }
                    else         { if (is_hub) L_WT4(false, false, true, true); else L_WT4(false, false, false, true); }
                } else {
                    if (has_lat) { if (is_hub) L_WT4(false, true, true, false);  else L_WT4(false, true, false, false); }
                    else         { if (is_hub) L_WT4(false, false, true, false); else L_WT4(false, false, false, false); }
                }
                #undef L_WT4
                return;
            }
            #define L_WDEC(TP, ST, HL) sybila_xgmi::xgmi_ar_wide_decode_3072_kernel<TP, ST, HL><<<num_tokens, (HL) ? 448 : 384, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, ring_dim, \
                partial_in, in_is_f32, static_cast<const uint16_t*>(extra_update_bf16), extra_before_ar, \
                latent_partial_f32, static_cast<const uint16_t*>(latent_norm_w_bf16), static_cast<uint16_t*>(latent_norm_out_bf16), \
                static_cast<const uint4*>(streams_in_bf16), static_cast<const uint16_t*>(write_logit_bf16), \
                static_cast<const uint16_t*>(retention_logit_bf16), static_cast<uint4*>(streams_out_bf16), \
                static_cast<const uint16_t*>(next_read_logit1), static_cast<const uint4*>(next_norm_w1), static_cast<uint4*>(next_out1_bf16), \
                static_cast<const uint16_t*>(next_read_logit2), static_cast<const uint4*>(next_norm_w2), static_cast<uint4*>(next_out2_bf16), \
                max_forget, eps)
            #define D_WDEC(TP) do { \
                if (num_tokens == 1) { if (has_lat) L_WDEC(TP, true, true); else L_WDEC(TP, true, false); } \
                else                 { if (has_lat) L_WDEC(TP, false, true); else L_WDEC(TP, false, false); } \
            } while (0)
            if (tp == 2)      D_WDEC(2);
            else if (tp == 4) D_WDEC(4);
            else              D_WDEC(8);
            #undef D_WDEC
            #undef L_WDEC
            return;
        }

        // Chunked Prefill Wide AR (uses full allocated ring_rows + Direct-Link Tree4 on TP4!)
        const int64_t max_toks_chunk = (sybila_xgmi::host_ring_rows(peers) * ring_dim) / need_dim;
        if (max_toks_chunk <= 0) return;
        const int32_t step_toks = (max_toks_chunk > 0x7FFFFFFFLL) ? 0x7FFFFFFF : int32_t(max_toks_chunk);
        const unsigned grid = (num_tokens >= 64) ? 64u : 8u;
        if (tree4_hub >= 0) {
            float* p1b2 = static_cast<float*>(peers->b2[p1]);
            const bool is_hub = ((r & 1) == tree4_hub);
            for (int32_t off = 0; off < num_tokens; off += step_toks) {
                const int32_t chunk = (num_tokens - off < step_toks) ? (num_tokens - off) : step_toks;
                #define L_WPF_T4(HL, HUB) sybila_xgmi::xgmi_ar_wide_prefill_tree4_3072_kernel<HL, HUB><<<grid, (HL) ? 448 : 384, 0, stream>>>( \
                    lb0, lb1, lb2, pb0, pb1, p1b2, lfl, p1fl, p2fl, seq_counter_dev, lt, \
                    partial_in, in_is_f32, static_cast<const uint16_t*>(extra_update_bf16), extra_before_ar, \
                    latent_partial_f32, static_cast<const uint16_t*>(latent_norm_w_bf16), static_cast<uint16_t*>(latent_norm_out_bf16), \
                    static_cast<const uint4*>(streams_in_bf16), static_cast<const uint16_t*>(write_logit_bf16), \
                    static_cast<const uint16_t*>(retention_logit_bf16), static_cast<uint4*>(streams_out_bf16), \
                    static_cast<const uint16_t*>(next_read_logit1), static_cast<const uint4*>(next_norm_w1), static_cast<uint4*>(next_out1_bf16), \
                    static_cast<const uint16_t*>(next_read_logit2), static_cast<const uint4*>(next_norm_w2), static_cast<uint4*>(next_out2_bf16), \
                    off, chunk, max_forget, eps)
                if (has_lat) { if (is_hub) L_WPF_T4(true, true);  else L_WPF_T4(true, false); }
                else         { if (is_hub) L_WPF_T4(false, true); else L_WPF_T4(false, false); }
                #undef L_WPF_T4
            }
            return;
        }
        for (int32_t off = 0; off < num_tokens; off += step_toks) {
            const int32_t chunk = (num_tokens - off < step_toks) ? (num_tokens - off) : step_toks;
            #define L_WPF(TP, HL) sybila_xgmi::xgmi_ar_wide_prefill_3072_kernel<TP, HL><<<grid, (HL) ? 448 : 384, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, \
                partial_in, in_is_f32, static_cast<const uint16_t*>(extra_update_bf16), extra_before_ar, \
                latent_partial_f32, static_cast<const uint16_t*>(latent_norm_w_bf16), static_cast<uint16_t*>(latent_norm_out_bf16), \
                static_cast<const uint4*>(streams_in_bf16), static_cast<const uint16_t*>(write_logit_bf16), \
                static_cast<const uint16_t*>(retention_logit_bf16), static_cast<uint4*>(streams_out_bf16), \
                static_cast<const uint16_t*>(next_read_logit1), static_cast<const uint4*>(next_norm_w1), static_cast<uint4*>(next_out1_bf16), \
                static_cast<const uint16_t*>(next_read_logit2), static_cast<const uint4*>(next_norm_w2), static_cast<uint4*>(next_out2_bf16), \
                off, chunk, max_forget, eps)
            if (tp == 2)      { if (has_lat) L_WPF(2, true); else L_WPF(2, false); }
            else if (tp == 4) { if (has_lat) L_WPF(4, true); else L_WPF(4, false); }
            else              { if (has_lat) L_WPF(8, true); else L_WPF(8, false); }
            #undef L_WPF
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
        if (num_tokens <= sybila_xgmi::kRingMaxToks && 2048 <= ring_dim && sybila_xgmi::host_ring_decode_ok(peers)) {
            #define L_HC_DEC(TP, ST) sybila_xgmi::xgmi_ar_hc_decode_2048_kernel<TP, ST><<<num_tokens, 256, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, ring_dim, \
                partial_in, in_is_f32, shared_in_bf16, static_cast<uint16_t*>(y_out_bf16), \
                static_cast<const uint16_t*>(h_in_bf16), inj_w_f32, static_cast<uint16_t*>(h_out_bf16), \
                static_cast<const uint16_t*>(next_hc_norm_w), static_cast<uint16_t*>(h_norm_out_bf16), eps)
            if (tp == 2)      { if (num_tokens == 1) L_HC_DEC(2, true); else L_HC_DEC(2, false); }
            else if (tp == 4) { if (num_tokens == 1) L_HC_DEC(4, true); else L_HC_DEC(4, false); }
            else              { if (num_tokens == 1) L_HC_DEC(8, true); else L_HC_DEC(8, false); }
            #undef L_HC_DEC
            return;
        }
        const int64_t max_toks_chunk = (sybila_xgmi::host_ring_rows(peers) * ring_dim) / 2048LL;
        if (max_toks_chunk <= 0) return;
        const int32_t step_toks = (max_toks_chunk > 0x7FFFFFFFLL) ? 0x7FFFFFFF : int32_t(max_toks_chunk);
        const unsigned grid = (num_tokens >= 64) ? 64u : 8u;
        for (int32_t off = 0; off < num_tokens; off += step_toks) {
            const int32_t chunk = (num_tokens - off < step_toks) ? (num_tokens - off) : step_toks;
            #define L_HC_PF(TP) sybila_xgmi::xgmi_ar_hc_prefill_2048_kernel<TP><<<grid, 256, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, \
                partial_in, in_is_f32, shared_in_bf16, static_cast<uint16_t*>(y_out_bf16), \
                static_cast<const uint16_t*>(h_in_bf16), inj_w_f32, static_cast<uint16_t*>(h_out_bf16), \
                static_cast<const uint16_t*>(next_hc_norm_w), static_cast<uint16_t*>(h_norm_out_bf16), off, chunk, eps)
            if (tp == 2)      L_HC_PF(2);
            else if (tp == 4) L_HC_PF(4);
            else              L_HC_PF(8);
            #undef L_HC_PF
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
        if (num_tokens <= sybila_xgmi::kRingMaxToks && 5120 <= ring_dim && sybila_xgmi::host_ring_decode_ok(peers)) {
            #define L_MHC_DEC(TP, ST) sybila_xgmi::xgmi_ar_mhc_decode_5120_kernel<TP, ST><<<num_tokens, 640, 0, stream>>>( \
                lb0, lb1, lb2, pb0, pb1, pb2, lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, ring_dim, \
                partial_in, in_is_f32, extra_in_bf16, \
                static_cast<const uint4*>(res_in_4h_bf16), post_mix_f32, comb_mix_f32, pre_mix_f32, \
                static_cast<const uint4*>(norm_w_bf16), static_cast<uint4*>(res_out_4h_bf16), \
                static_cast<uint4*>(out_normed_bf16), static_cast<uint4*>(aux_staging_bf16), aux_slot, eps)
            if (tp == 2)      { if (num_tokens == 1) L_MHC_DEC(2, true); else L_MHC_DEC(2, false); }
            else if (tp == 4) { if (num_tokens == 1) L_MHC_DEC(4, true); else L_MHC_DEC(4, false); }
            else              { if (num_tokens == 1) L_MHC_DEC(8, true); else L_MHC_DEC(8, false); }
            #undef L_MHC_DEC
            return;
        }
        const int64_t max_toks_chunk = (sybila_xgmi::host_ring_rows(peers) * ring_dim) / 5120LL;
        if (max_toks_chunk <= 0) return;
        const int32_t step_toks = (max_toks_chunk > 0x7FFFFFFFLL) ? 0x7FFFFFFF : int32_t(max_toks_chunk);
        const unsigned grid = (num_tokens >= 64) ? 64u : 8u;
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
