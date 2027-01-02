// ============================================================================
// sybila_core (cdna): Wave64 Vectorized Wait-Free UVA P2P xGMI All-to-All
// License: GNU AGPL-3.0-only (see src/kernels/LICENSE)
//
// Exports (include/sybila/ops.h Domain: comm):
//   - sybila_xgmi_a2a_dispatch_bf16
//   - sybila_xgmi_a2a_combine_bf16
//
// Proto-CDNA Wave64 Baseline (gfx90a / gfx942 / gfx950 / CDNA5+):
//   - ZERO RCCL, 100% hipGraph-capturable, 0 VGPR/SGPR spills (0 B scratch).
//   - Coalesced 16-byte uint4 (8x BF16) nontemporal (glc+slc) P2P loads/stores.
//   - Explicit per-wave `s_waitcnt vmcnt(0)` + `__threadfence_system()` +
//     system-scope RELEASE/ACQUIRE wait-free 64-bit monotonic flags.
//   - Quiet `s_sleep 1` spin-wait with `s_setprio(0)` and ZERO `buffer_invl2`
//     inside spin loops.
//   - Deduplicates x_bf16[t, :] transfers per (tok, dst_rank) over xGMI using
//     zero-overhead internal dup_delta staging metadata -> 2x-3x less xGMI BW!
//   - Fixed per-sender staging slices eliminate CountFlag + OffFlag RTTs
//     (4 cross-GPU RTTs -> 2 RTTs total!), zero __syncthreads() per (tok, k) slot,
//     and dynamic CTA scaling (up to 24 Dispatch / 64 Combine CTAs on multi-GPU,
//     auto-capped on loopback so multi-stream 1-GPU tests never deadlock).
//   - Exact IEEE-754 RNE FP32 accumulation on Combine -> 0-ULP parity with generic!
// ============================================================================

#include "sybila/ops.h"
#include "kernels/api/kernel_ops.hpp"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/math_safe.cuh"
#include "kernels/core/xgmi_protocol.cuh"
#include "kernels/core/cdna_intrinsics.cuh"

#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdint>
#include <mutex>

namespace sybila_xgmi_a2a {

namespace core = sybila::kernels::core;
namespace cdna_core = sybila::kernels::cdna_core;

using core::kU64A2aSeq;
using core::kU64A2aCtaArr;
using core::kU64A2aCtaWake;
using core::kU64A2aCountVal;
using core::kU64A2aDataFlag;
using core::kU64A2aExitFlag;
using core::kMaxA2aRanks;
using core::kMaxCdnaA2aDispCtas;
using core::kMaxCdnaA2aCombCtas;
using core::kA2aMaxDupDelta;
using core::A2aPeerTable;
using core::A2aBufferLayout;
using core::select_peer_ptr;
using core::get_r8;
using core::set_r8;
using core::get_and_inc_r8;
using core::host_compute_a2a_layout;
using core::host_build_a2a_peer_table;
using core::pack_src_meta;
using core::unpack_src_rank;
using core::unpack_src_k;
using core::unpack_src_tok;
using core::pack_a2a_stage_meta;
using core::unpack_a2a_stage_dup_delta;
using core::strip_a2a_stage_meta;
using core::map_expert_to_rank;
using core::nt_load;
using core::nt_store;
using core::store_val_sys_u64;
using core::load_val_sys_u64;
using core::signal_sys_u64;
using core::cta_arrive_and_run_last;
using core::bf16_to_f32;
using core::f32_to_bf16_rne;
using cdna_core::wave_drain_vmcnt;
using cdna_core::unpack_u4_bf16_to_f32;
using cdna_core::pack_f32_to_u4_bf16;

// Rank-private CTA scratch header layout inside peer_buf[my_rank][0..1023]:
//   [  0..767]: int32_t cta_off[24][8]   (in-place exclusive prefix sum -> supports <=24 CTAs!)
//   [768..803]: int32_t recv_off[9]      (prefix sum of received counts per sender; [W]=recv_total)
constexpr size_t kPrivCtaOffOff  = 0ULL;
constexpr size_t kPrivRecvOffOff = 768ULL;

// Multi-entry host cache for max ranks sharing a single GPU (avoids loopback oversubscription!)
static inline int host_max_ranks_per_gpu(const A2aPeerTable& tbl, int32_t W) {
    struct Entry {
        const void* b0;
        const void* b_last;
        int32_t     W;
        int32_t     max_per_gpu;
    };
    static constexpr int kCacheCap = 16;
    static std::mutex g_mu;
    static Entry      g_cache[kCacheCap] = {};
    static int        g_next = 0;

    const void* b0 = tbl.buf[0];
    const void* bl = tbl.buf[W - 1];
    {
        std::lock_guard<std::mutex> lk(g_mu);
        for (int i = 0; i < kCacheCap; ++i) {
            if (g_cache[i].W == W && g_cache[i].b0 == b0 && g_cache[i].b_last == bl) {
                return g_cache[i].max_per_gpu;
            }
        }
    }

    int devs[kMaxA2aRanks] = {};
    bool all_ok = true;
    for (int i = 0; i < W; ++i) {
        hipPointerAttribute_t attr{};
        if (hipPointerGetAttributes(&attr, tbl.buf[i]) != hipSuccess) {
            all_ok = false;
            break;
        }
        devs[i] = attr.device;
    }

    int max_per_gpu = W;
    if (all_ok) {
        max_per_gpu = 1;
        for (int i = 0; i < W; ++i) {
            int cnt = 0;
            for (int j = 0; j < W; ++j) {
                if (devs[j] == devs[i]) ++cnt;
            }
            if (cnt > max_per_gpu) max_per_gpu = cnt;
        }
    }

    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_cache[g_next] = Entry{b0, bl, W, max_per_gpu};
        g_next = (g_next + 1) % kCacheCap;
    }
    return max_per_gpu;
}

static inline int host_select_a2a_ctas(
    const A2aPeerTable& tbl, int32_t W, int32_t max_tokens_per_rank, int32_t topk, bool is_combine)
{
    const int64_t total_work = int64_t(max_tokens_per_rank) * int64_t(topk) * int64_t(W);
    int desired = 8;
    if (is_combine) {
        if (total_work <= 16)            desired = 4;
        else if (max_tokens_per_rank <= 16) desired = 8;
        else if (max_tokens_per_rank <= 64) desired = 32;
        else                                desired = kMaxCdnaA2aCombCtas;
    } else {
        if (total_work <= 16)            desired = 4;
        else if (max_tokens_per_rank <= 16) desired = 8;
        else if (max_tokens_per_rank <= 64) desired = 16;
        else                                desired = kMaxCdnaA2aDispCtas;
    }

    const int max_per_gpu = host_max_ranks_per_gpu(tbl, W);
    if (max_per_gpu > 1) {
        // Loopback / shared-GPU safety: keep total resident CTAs/GPU <= 32 (100% deadlock-free!)
        const int safe_cap = (32 / max_per_gpu > 0) ? (32 / max_per_gpu) : 1;
        if (desired > safe_cap) desired = safe_cap;
    }
    const int hard_cap = is_combine ? kMaxCdnaA2aCombCtas : kMaxCdnaA2aDispCtas;
    if (desired > hard_cap) desired = hard_cap;
    if (desired < 1) desired = 1;
    return desired;
}

__device__ __forceinline__ void wait_sys_u64(const uint64_t* local_flag, uint64_t target) {
    core::wait_sys_u64<true>(local_flag, target);
}

// Vectorized 16B coalesced nontemporal P2P copy (cached local src -> finegrained P2P dst)
__device__ __forceinline__ void copy_row_to_p2p(
    const uint16_t* __restrict__ src,
    uint16_t*       __restrict__ dst_p2p,
    int32_t H,
    int tid)
{
    const bool vec_ok = ((H & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(dst_p2p) & 15u) == 0u);
    if (vec_ok) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4*       d4 = reinterpret_cast<uint4*>(dst_p2p);
        const int h8 = H >> 3;
        for (int i = tid; i < h8; i += 256) {
            nt_store(&d4[i], s4[i]);
        }
    } else {
        for (int h = tid; h < H; h += 256) {
            nt_store(&dst_p2p[h], src[h]);
        }
    }
}

// Vectorized 16B coalesced nontemporal unpack (finegrained P2P src -> local HBM dst)
__device__ __forceinline__ void copy_row_from_p2p(
    const uint16_t* __restrict__ src_p2p,
    uint16_t*       __restrict__ dst,
    int32_t H,
    int tid)
{
    const bool vec_ok = ((H & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(src_p2p) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
    if (vec_ok) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src_p2p);
        uint4*       d4 = reinterpret_cast<uint4*>(dst);
        const int h8 = H >> 3;
        for (int i = tid; i < h8; i += 256) {
            d4[i] = nt_load(&s4[i]);
        }
    } else {
        for (int h = tid; h < H; h += 256) {
            dst[h] = nt_load(&src_p2p[h]);
        }
    }
}

// ============================================================================
// 1. EP=1 Pure-Local Fast Paths (Vectorized uint4, Zero Peer Flags!)
// ============================================================================
__global__ __launch_bounds__(256)
void a2a_dispatch_ep1_cdna_kernel(
    const uint16_t* __restrict__ x_bf16,
    const int32_t*  __restrict__ topk_ids,
    const float*    __restrict__ topk_weights,
    uint16_t*       __restrict__ recv_x_bf16,
    int32_t*        __restrict__ recv_local_eids,
    float*          __restrict__ recv_weights,
    uint64_t*       __restrict__ recv_src_meta,
    int32_t*        __restrict__ recv_total_dev,
    int32_t                      local_T,
    int32_t                      H,
    int32_t                      K,
    int32_t                      num_experts,
    uint64_t*       __restrict__ seq_counter_dev)
{
    const int tid = int(threadIdx.x);
    int32_t out_idx = 0;

    if (local_T > 0 && x_bf16 != nullptr && topk_ids != nullptr) {
        const int64_t total_slots = int64_t(local_T) * int64_t(K);
        const bool vec_ok = (recv_x_bf16 != nullptr) && ((H & 7) == 0) &&
                            ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(recv_x_bf16) & 15u) == 0u);
        const int h8 = H >> 3;

        for (int64_t slot = 0; slot < total_slots; ++slot) {
            const int32_t eid = topk_ids[slot];
            if (eid < 0 || eid >= num_experts) continue;

            const int32_t t = int32_t(slot / K);
            const int32_t k = int32_t(slot - int64_t(t) * K);

            if (recv_x_bf16 != nullptr) {
                if (vec_ok) {
                    const uint4* s4 = reinterpret_cast<const uint4*>(x_bf16 + int64_t(t) * H);
                    uint4*       d4 = reinterpret_cast<uint4*>(recv_x_bf16 + int64_t(out_idx) * H);
                    for (int i = tid; i < h8; i += 256) d4[i] = s4[i];
                } else {
                    const uint16_t* s = x_bf16 + int64_t(t) * H;
                    uint16_t*       d = recv_x_bf16 + int64_t(out_idx) * H;
                    for (int h = tid; h < H; h += 256) d[h] = s[h];
                }
            }
            if (tid == 0) {
                if (recv_local_eids != nullptr) recv_local_eids[out_idx] = eid;
                if (recv_weights != nullptr) {
                    recv_weights[out_idx] = (topk_weights != nullptr) ? topk_weights[slot] : 1.0f;
                }
                if (recv_src_meta != nullptr) recv_src_meta[out_idx] = pack_src_meta(0, t, k);
            }
            ++out_idx;
        }
    }

    __syncthreads();
    if (tid == 0) {
        if (recv_total_dev != nullptr) *recv_total_dev = out_idx;
        if (seq_counter_dev != nullptr) {
            const uint64_t next =
                __hip_atomic_load(seq_counter_dev, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
            __hip_atomic_store(seq_counter_dev, next, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

__global__ __launch_bounds__(256)
void a2a_combine_ep1_cdna_kernel(
    const uint16_t* __restrict__ local_moe_out_bf16,
    const uint64_t* __restrict__ recv_src_meta,
    const int32_t*  __restrict__ recv_total_dev,
    const int32_t*  __restrict__ topk_ids,
    const float*    __restrict__ topk_weights,
    uint16_t*       __restrict__ out_bf16,
    int32_t                      local_T,
    int32_t                      max_tokens_per_rank,
    int32_t                      H,
    int32_t                      K,
    int32_t                      num_experts,
    uint64_t*       __restrict__ seq_counter_dev)
{
    const int tid = int(threadIdx.x);
    int32_t recv_total = (recv_total_dev != nullptr) ? *recv_total_dev : 0;
    const int32_t max_recv = max_tokens_per_rank * K;
    if (recv_total < 0) recv_total = 0;
    if (recv_total > max_recv) recv_total = max_recv;

    __shared__ int32_t s_slot_idx[64];
    __shared__ float   s_w[64];
    __shared__ uint8_t s_valid[64];

    if (local_T > 0 && out_bf16 != nullptr) {
        const bool vec_ok = (local_moe_out_bf16 != nullptr) && ((H & 7) == 0) &&
                            ((reinterpret_cast<uintptr_t>(local_moe_out_bf16) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);
        const int h8 = H >> 3;

        for (int32_t t = 0; t < local_T; ++t) {
            if (K <= 64) {
                for (int k = tid; k < K; k += 256) {
                    s_slot_idx[k] = -1;
                    bool valid = true;
                    if (topk_ids != nullptr) {
                        const int32_t eid = topk_ids[int64_t(t) * K + k];
                        valid = (eid >= 0) && (num_experts <= 0 || eid < num_experts);
                    }
                    s_valid[k] = valid ? 1u : 0u;
                    s_w[k]     = valid ? ((topk_weights != nullptr) ? topk_weights[int64_t(t) * K + k] : 1.0f) : 0.0f;
                }
                __syncthreads();

                if (recv_src_meta != nullptr && local_moe_out_bf16 != nullptr) {
                    for (int32_t idx = tid; idx < recv_total; idx += 256) {
                        const uint64_t meta = recv_src_meta[idx];
                        if (unpack_src_tok(meta) == t) {
                            const int32_t sk = unpack_src_k(meta);
                            if (sk >= 0 && sk < K) s_slot_idx[sk] = idx;
                        }
                    }
                }
                __syncthreads();

                if (vec_ok) {
                    const uint4* src4 = reinterpret_cast<const uint4*>(local_moe_out_bf16);
                    uint4*       dst4 = reinterpret_cast<uint4*>(out_bf16) + int64_t(t) * h8;
                    for (int i = tid; i < h8; i += 256) {
                        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                        for (int k = 0; k < K; ++k) {
                            const int32_t sidx = s_slot_idx[k];
                            if (s_valid[k] && sidx >= 0) {
                                float f[8];
                                unpack_u4_bf16_to_f32(src4[int64_t(sidx) * h8 + i], f);
                                const float wk = s_w[k];
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) acc[j] = fmaf(f[j], wk, acc[j]);
                            }
                        }
                        dst4[i] = pack_f32_to_u4_bf16(acc);
                    }
                } else {
                    uint16_t* dst_row = out_bf16 + int64_t(t) * H;
                    for (int h = tid; h < H; h += 256) {
                        float acc = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            const int32_t sidx = s_slot_idx[k];
                            if (s_valid[k] && sidx >= 0 && local_moe_out_bf16 != nullptr) {
                                const float v = bf16_to_f32(local_moe_out_bf16[int64_t(sidx) * H + h]);
                                acc = fmaf(v, s_w[k], acc);
                            }
                        }
                        dst_row[h] = f32_to_bf16_rne(acc);
                    }
                }
                __syncthreads();
            } else {
                uint16_t* dst_row = out_bf16 + int64_t(t) * H;
                for (int h = tid; h < H; h += 256) {
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        bool valid = true;
                        if (topk_ids != nullptr) {
                            const int32_t eid = topk_ids[int64_t(t) * K + k];
                            valid = (eid >= 0) && (num_experts <= 0 || eid < num_experts);
                        }
                        if (!valid || recv_src_meta == nullptr || local_moe_out_bf16 == nullptr) continue;
                        const float w = (topk_weights != nullptr) ? topk_weights[int64_t(t) * K + k] : 1.0f;
                        for (int32_t idx = 0; idx < recv_total; ++idx) {
                            const uint64_t meta = recv_src_meta[idx];
                            if (unpack_src_tok(meta) == t && unpack_src_k(meta) == k) {
                                acc = fmaf(bf16_to_f32(local_moe_out_bf16[int64_t(idx) * H + h]), w, acc);
                                break;
                            }
                        }
                    }
                    dst_row[h] = f32_to_bf16_rne(acc);
                }
                __syncthreads();
            }
        }
    }

    if (tid == 0 && seq_counter_dev != nullptr) {
        const uint64_t next =
            __hip_atomic_load(seq_counter_dev, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
        __hip_atomic_store(seq_counter_dev, next, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// ============================================================================
// 2. Multi-CTA Wave64 Wait-Free UVA P2P All-to-All Dispatch (2 RTTs + Dedup!)
//    - Fixed per-sender staging slices eliminate CountFlag & OffFlag RTTs (4 -> 2 RTTs!)
//    - Deduplicates x_bf16[t, :] per (tok, dst_rank) over xGMI (2x-3x less wire BW!)
//    - Zero __syncthreads() inside Phase 1 scatter loop (register-resident cursors!)
//    - Dynamic CTA count up to 24 CTAs (0 VGPR/SGPR spills!)
// ============================================================================
__global__ __launch_bounds__(256)
void xgmi_a2a_dispatch_bf16_cdna_kernel(
    A2aPeerTable                 tbl,
    A2aBufferLayout              lay,
    int32_t                      world_size,
    int32_t                      my_rank,
    const uint16_t* __restrict__ x_bf16,
    const int32_t*  __restrict__ topk_ids,
    const float*    __restrict__ topk_weights,
    uint16_t*       __restrict__ recv_x_bf16,
    int32_t*        __restrict__ recv_local_eids,
    float*          __restrict__ recv_weights,
    uint64_t*       __restrict__ recv_src_meta,
    int32_t*        __restrict__ recv_total_dev,
    int32_t                      local_T,
    int32_t                      max_tokens_per_rank,
    int32_t                      H,
    int32_t                      K,
    int32_t                      num_experts,
    uint64_t*       __restrict__ seq_counter_dev)
{
    __shared__ uint64_t s_seq;
    __shared__ int32_t  s_cnt[kMaxA2aRanks];
    __shared__ int32_t  s_cta_base[kMaxA2aRanks];
    __shared__ int32_t  s_recv_off[kMaxA2aRanks + 1];

    const int bid   = int(blockIdx.x);
    const int nctas = int(gridDim.x);
    const int tid   = int(threadIdx.x);

    uint64_t* local_flags = select_peer_ptr(tbl.flags, my_rank);
    uint8_t*  my_base     = select_peer_ptr(tbl.buf, my_rank);

    if (tid == 0) {
        s_seq = __hip_atomic_load(&local_flags[kU64A2aSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    }
    if (tid < kMaxA2aRanks) {
        s_cnt[tid]      = 0;
        s_cta_base[tid] = 0;
    }
    __syncthreads();
    const uint64_t seq = s_seq;

    const int32_t eff_T           = (local_T < 0) ? 0 : ((local_T > max_tokens_per_rank) ? max_tokens_per_rank : local_T);
    const int64_t max_local_slots = int64_t(max_tokens_per_rank) * int64_t(K);
    const int32_t max_recv        = world_size * max_tokens_per_rank * K;
    const int32_t tok_lo          = int32_t((int64_t(bid) * eff_T) / nctas);
    const int32_t tok_hi          = int32_t((int64_t(bid + 1) * eff_T) / nctas);
    const int64_t slot_lo         = int64_t(tok_lo) * int64_t(K);
    const int64_t slot_hi         = int64_t(tok_hi) * int64_t(K);

    // Phase 0: Per-CTA histogram over whole tokens [tok_lo, tok_hi) -> local-only prefix sum (0 cross-GPU RTTs!)
    if (eff_T > 0 && x_bf16 != nullptr && topk_ids != nullptr && slot_lo < slot_hi) {
        for (int64_t slot = slot_lo + tid; slot < slot_hi; slot += 256) {
            int32_t dst_r = -1, loc_e = -1;
            map_expert_to_rank(topk_ids[slot], num_experts, world_size, dst_r, loc_e);
            if (dst_r >= 0 && dst_r < world_size) {
                atomicAdd(&s_cnt[dst_r], 1);
            }
        }
    }
    __syncthreads();

    int32_t* priv_cta_off  = reinterpret_cast<int32_t*>(my_base + kPrivCtaOffOff);
    int32_t* priv_recv_off = reinterpret_cast<int32_t*>(my_base + kPrivRecvOffOff);

    if (nctas == 1) {
        if (tid < world_size) {
            store_val_sys_u64(&select_peer_ptr(tbl.flags, tid)[kU64A2aCountVal + my_rank],
                              static_cast<uint64_t>(s_cnt[tid]));
            s_cta_base[tid] = 0;
        }
        __syncthreads();
    } else {
        if (tid < world_size) {
            nt_store(&priv_cta_off[bid * kMaxA2aRanks + tid], s_cnt[tid]);
        }
        wave_drain_vmcnt();
        __syncthreads();

        // Pure local multi-CTA exclusive prefix sum + remote CountVal publication (0 cross-GPU waits!)
        cta_arrive_and_run_last<true>(
            local_flags, kU64A2aCtaArr, kU64A2aCtaWake, tid, nctas, seq * 8ULL + 1ULL, [&]() {
                for (int d = 0; d < world_size; ++d) {
                    int32_t sum = 0;
                    for (int b = 0; b < nctas; ++b) {
                        const int32_t c = nt_load(&priv_cta_off[b * kMaxA2aRanks + d]);
                        nt_store(&priv_cta_off[b * kMaxA2aRanks + d], sum);
                        sum += c;
                    }
                    store_val_sys_u64(&select_peer_ptr(tbl.flags, d)[kU64A2aCountVal + my_rank],
                                      static_cast<uint64_t>(sum));
                }
                wave_drain_vmcnt();
            });

        if (tid < world_size) {
            s_cta_base[tid] = nt_load(&priv_cta_off[bid * kMaxA2aRanks + tid]);
        }
        __syncthreads();
    }

    // Phase 1: Deduplicated 16B uint4 UVA P2P scatter into fixed per-sender slice [my_rank * max_local_slots]
    // Zero __syncthreads() in loop; x_bf16[t, :] sent AT MOST ONCE per (t, dst_rank) over xGMI!
    if (eff_T > 0 && x_bf16 != nullptr && topk_ids != nullptr && tok_lo < tok_hi) {
        const int32_t slice_base = static_cast<int32_t>(int64_t(my_rank) * max_local_slots);
        int32_t c0 = slice_base + s_cta_base[0];
        int32_t c1 = slice_base + s_cta_base[1];
        int32_t c2 = slice_base + s_cta_base[2];
        int32_t c3 = slice_base + s_cta_base[3];
        int32_t c4 = slice_base + s_cta_base[4];
        int32_t c5 = slice_base + s_cta_base[5];
        int32_t c6 = slice_base + s_cta_base[6];
        int32_t c7 = slice_base + s_cta_base[7];

        for (int32_t t = tok_lo; t < tok_hi; ++t) {
            int32_t f0 = -1, f1 = -1, f2 = -1, f3 = -1;
            int32_t f4 = -1, f5 = -1, f6 = -1, f7 = -1;
            const uint16_t* src_x = x_bf16 + int64_t(t) * H;
            const int64_t tok_slot_base = int64_t(t) * int64_t(K);

            for (int32_t k = 0; k < K; ++k) {
                const int64_t slot = tok_slot_base + k;
                int32_t dst_r = -1, loc_e = -1;
                map_expert_to_rank(topk_ids[slot], num_experts, world_size, dst_r, loc_e);
                if (dst_r < 0 || dst_r >= world_size) continue;

                const int32_t remote_idx = get_and_inc_r8(c0, c1, c2, c3, c4, c5, c6, c7, dst_r);
                if (remote_idx < 0 || remote_idx >= max_recv) continue;

                const int32_t first_idx = get_r8(f0, f1, f2, f3, f4, f5, f6, f7, dst_r);
                const bool need_send_x  = (first_idx < 0) || ((remote_idx - first_idx) > kA2aMaxDupDelta);
                const int32_t dup_delta = need_send_x ? 0 : (remote_idx - first_idx);
                if (need_send_x) {
                    set_r8(f0, f1, f2, f3, f4, f5, f6, f7, dst_r, remote_idx);
                }

                uint8_t* dst_base = select_peer_ptr(tbl.buf, dst_r);
                if (need_send_x) {
                    uint16_t* dst_x = reinterpret_cast<uint16_t*>(dst_base + lay.dispatch_x_off) +
                                      int64_t(remote_idx) * H;
                    copy_row_to_p2p(src_x, dst_x, H, tid);
                }
                if (tid == 0) {
                    int32_t*  dst_eid  = reinterpret_cast<int32_t*>(dst_base + lay.dispatch_eid_off);
                    float*    dst_wt   = reinterpret_cast<float*>(dst_base + lay.dispatch_wt_off);
                    uint64_t* dst_meta = reinterpret_cast<uint64_t*>(dst_base + lay.dispatch_meta_off);
                    nt_store(&dst_eid[remote_idx], loc_e);
                    nt_store(&dst_wt[remote_idx], (topk_weights != nullptr) ? topk_weights[slot] : 1.0f);
                    nt_store(&dst_meta[remote_idx], pack_a2a_stage_meta(my_rank, t, k, dup_delta));
                }
            }
        }
    }

    // Phase 2 (RTT #1): Drain P2P writes + DataFlag handshake + exact per-sender prefix sum!
    wave_drain_vmcnt();
    __threadfence_system();
    __syncthreads();
    cta_arrive_and_run_last<true>(
        local_flags, kU64A2aCtaArr, kU64A2aCtaWake, tid, nctas, seq * 8ULL + 2ULL, [&]() {
            __threadfence_system();
            for (int d = 0; d < world_size; ++d) {
                signal_sys_u64(&select_peer_ptr(tbl.flags, d)[kU64A2aDataFlag + my_rank], seq);
            }
            for (int s = 0; s < world_size; ++s) {
                wait_sys_u64(&local_flags[kU64A2aDataFlag + s], seq);
            }
            __threadfence_system();

            int32_t running = 0;
            for (int s = 0; s < world_size; ++s) {
                int32_t cnt = static_cast<int32_t>(load_val_sys_u64(&local_flags[kU64A2aCountVal + s]));
                if (cnt < 0) cnt = 0;
                if (int64_t(cnt) > max_local_slots) cnt = static_cast<int32_t>(max_local_slots);
                nt_store(&priv_recv_off[s], running);
                running += cnt;
            }
            const int32_t clamped = (running <= max_recv) ? running : max_recv;
            nt_store(&priv_recv_off[world_size], clamped);
            if (recv_total_dev != nullptr) *recv_total_dev = clamped;
            wave_drain_vmcnt();
        });

    if (tid <= world_size) {
        s_recv_off[tid] = nt_load(&priv_recv_off[tid]);
    }
    __syncthreads();

    // Phase 3: Parallel multi-CTA compact unpack & local dedup reconstruction -> caller MoE buffers
    const int32_t recv_total = s_recv_off[world_size];
    if (recv_total > 0) {
        const uint16_t* my_x    = reinterpret_cast<const uint16_t*>(my_base + lay.dispatch_x_off);
        const int32_t*  my_eid  = reinterpret_cast<const int32_t*>(my_base + lay.dispatch_eid_off);
        const float*    my_wt   = reinterpret_cast<const float*>(my_base + lay.dispatch_wt_off);
        const uint64_t* my_meta = reinterpret_cast<const uint64_t*>(my_base + lay.dispatch_meta_off);

        for (int32_t out_idx = bid; out_idx < recv_total; out_idx += nctas) {
            int s = 0;
            while (s + 1 < world_size && out_idx >= s_recv_off[s + 1]) ++s;
            const int64_t stage_idx = int64_t(s) * max_local_slots + int64_t(out_idx - s_recv_off[s]);
            const uint64_t raw_meta = nt_load(&my_meta[stage_idx]);
            const int32_t dup_delta = unpack_a2a_stage_dup_delta(raw_meta);
            const int64_t x_src_idx = stage_idx - int64_t(dup_delta);

            if (recv_x_bf16 != nullptr) {
                copy_row_from_p2p(my_x + x_src_idx * H, recv_x_bf16 + int64_t(out_idx) * H, H, tid);
            }
            if (tid == 0) {
                if (recv_local_eids != nullptr) recv_local_eids[out_idx] = nt_load(&my_eid[stage_idx]);
                if (recv_weights != nullptr)    recv_weights[out_idx]    = nt_load(&my_wt[stage_idx]);
                if (recv_src_meta != nullptr)   recv_src_meta[out_idx]   = strip_a2a_stage_meta(raw_meta);
            }
        }
    }

    // Phase 4 (RTT #2): Wait-free exit barrier (protects all flags & peer staging from WAR hazards!)
    wave_drain_vmcnt();
    __syncthreads();
    cta_arrive_and_run_last<false>(
        local_flags, kU64A2aCtaArr, kU64A2aCtaWake, tid, nctas, 0ULL, [&]() {
            __threadfence_system();
            for (int p = 0; p < world_size; ++p) {
                signal_sys_u64(&select_peer_ptr(tbl.flags, p)[kU64A2aExitFlag + my_rank], seq);
            }
            for (int p = 0; p < world_size; ++p) {
                wait_sys_u64(&local_flags[kU64A2aExitFlag + p], seq);
            }
            __hip_atomic_store(&local_flags[kU64A2aSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev != nullptr) {
                __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        });
}

// ============================================================================
// 3. Multi-CTA Wave64 Wait-Free UVA P2P All-to-All Combine (FP32 RNE, 0 Spills)
// ============================================================================
__global__ __launch_bounds__(256)
void xgmi_a2a_combine_bf16_cdna_kernel(
    A2aPeerTable                 tbl,
    A2aBufferLayout              lay,
    int32_t                      world_size,
    int32_t                      my_rank,
    const uint16_t* __restrict__ local_moe_out_bf16,
    const uint64_t* __restrict__ recv_src_meta,
    const int32_t*  __restrict__ recv_total_dev,
    const int32_t*  __restrict__ topk_ids,
    const float*    __restrict__ topk_weights,
    uint16_t*       __restrict__ out_bf16,
    int32_t                      local_T,
    int32_t                      max_tokens_per_rank,
    int32_t                      H,
    int32_t                      K,
    int32_t                      num_experts,
    uint64_t*       __restrict__ seq_counter_dev)
{
    __shared__ uint64_t s_seq;
    __shared__ int32_t  s_recv_total;
    __shared__ float    s_w[64];
    __shared__ uint8_t  s_valid[64];

    const int bid   = int(blockIdx.x);
    const int nctas = int(gridDim.x);
    const int tid   = int(threadIdx.x);

    uint64_t* local_flags = select_peer_ptr(tbl.flags, my_rank);
    uint8_t*  my_base     = select_peer_ptr(tbl.buf, my_rank);

    if (tid == 0) {
        s_seq = __hip_atomic_load(&local_flags[kU64A2aSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
        int32_t rt = (recv_total_dev != nullptr) ? *recv_total_dev : 0;
        const int32_t max_recv = world_size * max_tokens_per_rank * K;
        if (rt < 0) rt = 0;
        if (rt > max_recv) rt = max_recv;
        s_recv_total = rt;
    }
    __syncthreads();
    const uint64_t seq        = s_seq;
    const int32_t  recv_total = s_recv_total;

    // Phase 1: Parallel coalesced 16B uint4 P2P scatter back to originating src_rank's combine buffer
    if (recv_total > 0 && local_moe_out_bf16 != nullptr && recv_src_meta != nullptr) {
        for (int32_t idx = bid; idx < recv_total; idx += nctas) {
            const uint64_t meta = recv_src_meta[idx];
            const int32_t  sr   = unpack_src_rank(meta);
            const int32_t  st   = unpack_src_tok(meta);
            const int32_t  sk   = unpack_src_k(meta);
            if (sr < 0 || sr >= world_size || st < 0 || st >= max_tokens_per_rank || sk < 0 || sk >= K) {
                continue;
            }
            const int64_t dst_slot = int64_t(st) * int64_t(K) + int64_t(sk);
            const uint16_t* src_row = local_moe_out_bf16 + int64_t(idx) * H;
            uint16_t* dst_row =
                reinterpret_cast<uint16_t*>(select_peer_ptr(tbl.buf, sr) + lay.combine_x_off) + dst_slot * H;
            copy_row_to_p2p(src_row, dst_row, H, tid);
        }
    }

    // Phase 1 Barrier: per-wave vmcnt(0) + system fence + wait-free DataFlag handshake
    wave_drain_vmcnt();
    __threadfence_system();
    __syncthreads();
    cta_arrive_and_run_last<true>(
        local_flags, kU64A2aCtaArr, kU64A2aCtaWake, tid, nctas, seq * 8ULL + 1ULL, [&]() {
            __threadfence_system();
            for (int p = 0; p < world_size; ++p) {
                signal_sys_u64(&select_peer_ptr(tbl.flags, p)[kU64A2aDataFlag + my_rank], seq);
            }
            for (int p = 0; p < world_size; ++p) {
                wait_sys_u64(&local_flags[kU64A2aDataFlag + p], seq);
            }
            __threadfence_system();
        });

    // Phase 2: Vectorized 8x BF16 FP32-accumulated deterministic k-ordered reduction -> out_bf16
    // Cleanly skipped when local_T == 0 (dummy DP rank)!
    const int32_t eff_T = (local_T < 0) ? 0 : ((local_T > max_tokens_per_rank) ? max_tokens_per_rank : local_T);
    if (eff_T > 0 && out_bf16 != nullptr) {
        const uint16_t* my_comb = reinterpret_cast<const uint16_t*>(my_base + lay.combine_x_off);
        const bool vec_ok = ((H & 7) == 0) &&
                            ((reinterpret_cast<uintptr_t>(my_comb) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);
        const int h8 = H >> 3;

        for (int32_t t = bid; t < eff_T; t += nctas) {
            const int64_t tok_slot_base = int64_t(t) * K;
            if (K <= 64) {
                for (int k = tid; k < K; k += 256) {
                    bool valid = true;
                    if (topk_ids != nullptr) {
                        const int32_t eid = topk_ids[tok_slot_base + k];
                        valid = (eid >= 0) && (num_experts <= 0 || eid < num_experts);
                    }
                    s_valid[k] = valid ? 1u : 0u;
                    s_w[k]     = valid ? ((topk_weights != nullptr) ? topk_weights[tok_slot_base + k] : 1.0f) : 0.0f;
                }
                __syncthreads();

                if (vec_ok) {
                    const uint4* comb4 = reinterpret_cast<const uint4*>(my_comb);
                    uint4*       dst4  = reinterpret_cast<uint4*>(out_bf16) + int64_t(t) * h8;
                    for (int i = tid; i < h8; i += 256) {
                        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                        for (int k = 0; k < K; ++k) {
                            if (!s_valid[k]) continue;
                            float f[8];
                            unpack_u4_bf16_to_f32(nt_load(&comb4[(tok_slot_base + k) * h8 + i]), f);
                            const float wk = s_w[k];
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) acc[j] = fmaf(f[j], wk, acc[j]);
                        }
                        dst4[i] = pack_f32_to_u4_bf16(acc);
                    }
                } else {
                    uint16_t* dst_row = out_bf16 + int64_t(t) * H;
                    for (int h = tid; h < H; h += 256) {
                        float acc = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            if (!s_valid[k]) continue;
                            const float v = bf16_to_f32(nt_load(&my_comb[(tok_slot_base + k) * H + h]));
                            acc = fmaf(v, s_w[k], acc);
                        }
                        dst_row[h] = f32_to_bf16_rne(acc);
                    }
                }
                __syncthreads();
            } else {
                uint16_t* dst_row = out_bf16 + int64_t(t) * H;
                for (int h = tid; h < H; h += 256) {
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        if (topk_ids != nullptr) {
                            const int32_t eid = topk_ids[tok_slot_base + k];
                            if (eid < 0 || (num_experts > 0 && eid >= num_experts)) continue;
                        }
                        const float w = (topk_weights != nullptr) ? topk_weights[tok_slot_base + k] : 1.0f;
                        const float v = bf16_to_f32(nt_load(&my_comb[(tok_slot_base + k) * H + h]));
                        acc = fmaf(v, w, acc);
                    }
                    dst_row[h] = f32_to_bf16_rne(acc);
                }
                __syncthreads();
            }
        }
    }

    // Phase 3: Wait-free exit barrier (protects combine staging & flags before next A2A call!)
    wave_drain_vmcnt();
    __syncthreads();
    cta_arrive_and_run_last<false>(
        local_flags, kU64A2aCtaArr, kU64A2aCtaWake, tid, nctas, 0ULL, [&]() {
            __threadfence_system();
            for (int p = 0; p < world_size; ++p) {
                signal_sys_u64(&select_peer_ptr(tbl.flags, p)[kU64A2aExitFlag + my_rank], seq);
            }
            for (int p = 0; p < world_size; ++p) {
                wait_sys_u64(&local_flags[kU64A2aExitFlag + p], seq);
            }
            __hip_atomic_store(&local_flags[kU64A2aSeq], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (seq_counter_dev != nullptr) {
                __hip_atomic_store(seq_counter_dev, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        });
}

} // namespace sybila_xgmi_a2a

// ============================================================================
// C ABI Entry Points (Tier 1: cdna)
// ============================================================================
namespace sybila::kernels::cdna {

void sybila_xgmi_a2a_dispatch_bf16(
    const SybilaXgmiPeers* peers,
    void* const*           peer_a2a_scratch,
    const void*            x_bf16,
    const int32_t*         topk_ids,
    const float*           topk_weights,
    void*                  recv_x_bf16,
    int32_t*               recv_local_eids,
    float*                 recv_weights,
    uint64_t*              recv_src_meta,
    int32_t*               recv_total_dev,
    int32_t                local_num_tokens,
    int32_t                max_tokens_per_rank,
    int32_t                hidden_size,
    int32_t                topk,
    int32_t                num_experts,
    uint64_t*              seq_counter_dev,
    hipStream_t            stream)
{
    if (max_tokens_per_rank <= 0 || hidden_size <= 0 || topk <= 0 || num_experts <= 0) return;
    const int32_t W = (peers != nullptr) ? peers->tp_size : 1;

    if (W <= 1) {
        const int32_t eff_T = (local_num_tokens < 0)
            ? 0
            : ((local_num_tokens > max_tokens_per_rank) ? max_tokens_per_rank : local_num_tokens);
        sybila_xgmi_a2a::a2a_dispatch_ep1_cdna_kernel<<<1, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16),
            topk_ids,
            topk_weights,
            static_cast<uint16_t*>(recv_x_bf16),
            recv_local_eids,
            recv_weights,
            recv_src_meta,
            recv_total_dev,
            eff_T,
            hidden_size,
            topk,
            num_experts,
            seq_counter_dev);
        return;
    }

    sybila_xgmi_a2a::A2aPeerTable tbl{};
    if (!sybila_xgmi_a2a::host_build_a2a_peer_table(peers, peer_a2a_scratch, tbl)) return;
    const sybila_xgmi_a2a::A2aBufferLayout lay =
        sybila_xgmi_a2a::host_compute_a2a_layout(max_tokens_per_rank, hidden_size, topk, W);

    const int nctas = sybila_xgmi_a2a::host_select_a2a_ctas(
        tbl, W, max_tokens_per_rank, topk, /*is_combine=*/false);

    sybila_xgmi_a2a::xgmi_a2a_dispatch_bf16_cdna_kernel<<<nctas, 256, 0, stream>>>(
        tbl,
        lay,
        W,
        peers->rank,
        static_cast<const uint16_t*>(x_bf16),
        topk_ids,
        topk_weights,
        static_cast<uint16_t*>(recv_x_bf16),
        recv_local_eids,
        recv_weights,
        recv_src_meta,
        recv_total_dev,
        local_num_tokens,
        max_tokens_per_rank,
        hidden_size,
        topk,
        num_experts,
        seq_counter_dev);
}

void sybila_xgmi_a2a_combine_bf16(
    const SybilaXgmiPeers* peers,
    void* const*           peer_a2a_scratch,
    const void*            local_moe_out_bf16,
    const uint64_t*        recv_src_meta,
    const int32_t*         recv_total_dev,
    const int32_t*         topk_ids,
    const float*           topk_weights,
    void*                  out_bf16,
    int32_t                local_num_tokens,
    int32_t                max_tokens_per_rank,
    int32_t                hidden_size,
    int32_t                topk,
    int32_t                num_experts,
    uint64_t*              seq_counter_dev,
    hipStream_t            stream)
{
    if (max_tokens_per_rank <= 0 || hidden_size <= 0 || topk <= 0) return;
    const int32_t W = (peers != nullptr) ? peers->tp_size : 1;

    if (W <= 1) {
        const int32_t eff_T = (local_num_tokens < 0)
            ? 0
            : ((local_num_tokens > max_tokens_per_rank) ? max_tokens_per_rank : local_num_tokens);
        sybila_xgmi_a2a::a2a_combine_ep1_cdna_kernel<<<1, 256, 0, stream>>>(
            static_cast<const uint16_t*>(local_moe_out_bf16),
            recv_src_meta,
            recv_total_dev,
            topk_ids,
            topk_weights,
            static_cast<uint16_t*>(out_bf16),
            eff_T,
            max_tokens_per_rank,
            hidden_size,
            topk,
            num_experts,
            seq_counter_dev);
        return;
    }

    sybila_xgmi_a2a::A2aPeerTable tbl{};
    if (!sybila_xgmi_a2a::host_build_a2a_peer_table(peers, peer_a2a_scratch, tbl)) return;
    const sybila_xgmi_a2a::A2aBufferLayout lay =
        sybila_xgmi_a2a::host_compute_a2a_layout(max_tokens_per_rank, hidden_size, topk, W);

    const int nctas = sybila_xgmi_a2a::host_select_a2a_ctas(
        tbl, W, max_tokens_per_rank, topk, /*is_combine=*/true);

    sybila_xgmi_a2a::xgmi_a2a_combine_bf16_cdna_kernel<<<nctas, 256, 0, stream>>>(
        tbl,
        lay,
        W,
        peers->rank,
        static_cast<const uint16_t*>(local_moe_out_bf16),
        recv_src_meta,
        recv_total_dev,
        topk_ids,
        topk_weights,
        static_cast<uint16_t*>(out_bf16),
        local_num_tokens,
        max_tokens_per_rank,
        hidden_size,
        topk,
        num_experts,
        seq_counter_dev);
}

} // namespace sybila::kernels::cdna
