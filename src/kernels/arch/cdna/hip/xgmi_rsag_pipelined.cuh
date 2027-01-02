#pragma once

// ============================================================================
// sybila_core: Universal Overlapped Multi-Buffered Pipelined RS+AG Collectives
//
// Designed to be `#include "xgmi_rsag_pipelined.cuh"` at file scope inside
// `src/kernels/arch/cdna/hip/xgmi_p2p.hip` right after `} // namespace sybila_xgmi`
// (reuses `sybila_xgmi::*` IEEE-754 RNE, nontemporal 16B load/store, flag layout,
// `xgmi_signal_uc64` / `xgmi_wait_ge_uc64`, and `xgmi_pf_{entry,exit}_barrier`).
//
// Supported Topologies (ZERO topology hardcoding — driven by `ResolvedXgmiTopo`):
//   1. TP=2 (intra-OAM / inter-OAM / Host-Staged PCIe) — S = 3 ring, <= 64 CTAs
//   2. TP=4 Hypercube / FullMesh / Host-Staged PCIe    — S = 4 ring, <= 48 CTAs
//   3. TP=4 Asymmetric Direct-Link Tree4 (100% 1-hop)  — S = 4 ring, <= 64 CTAs
//   4. TP=8 Hypercube / Twisted-Cube / FullMesh / PCIe — S = 4 ring, <= 32 CTAs
//
// Why this saturates xGMI silicon (~150-160 GB/s uni on MI250, proportionally on
// MI300X / MI325X / MI355X):
//   - Per-CTA independent micro-chunk pipeline: ZERO cross-CTA barriers inside
//     the chunk loop (only 1 grid entry barrier + 1 grid exit barrier total!).
//   - TX-first overlapped scheduling: pushes next micro-chunk's RS while current
//     chunk's RS/AG are in flight on RX links and previous chunk's AG drains to
//     local HBM, keeping both TX & RX xGMI links continuously fed.
//   - Direct multi-link AG forwarding in TP=4/Tree4/TP=8: eliminates intermediate
//     `out_bf16` HBM re-reads and `cdna_inv_l1()`, writing each output element once.
//   - 4x-unrolled 16B `uint4` nontemporal streaming bursts (`glc_load_u4` +
//     `glc_slc_store_u4`), hoisted `!extra_after` fastpath (0 VGPR/SGPR spills!).
//   - 0-ULP bit-exact IEEE-754 RNE FP32 reduction order (`det_add`) matching
//     `xgmi_ar_rsag_tp{2,4,8}` and `xgmi_ar_rsag_tree4`; 100% in-place safe
//     (`out_bf16 == partial_in` and `out_bf16 == extra_bf16`).
//
// ============================================================================
// Flag Budget & Monotonicity Proof (strictly inside `flags[rank][0..191]`!)
// ============================================================================
//   Each rank allocates `uint64_t flags[512]` (4 KiB):
//     [  0..191] = kU64Data0/1/2 (192 u64s, governed by kU64GlobalSeq!)
//     [192..255] = LocalDone / GlobalSeq / PfArr / PfWake
//     [256..319] = standalone sybila_xgmi_barrier (UNTOUCHED)
//     [320..415] = PfFree0/1/2 & PfData0/1/2 (entry/exit barriers ONLY)
//     [416..511] = All-to-All protocol in xgmi_protocol.cuh (UNTOUCHED)
//
//   Per-CTA monotonic channels (1 u64 per CTA per hop; micro-chunk c signals
//   `seq0 + c`, so a single monotonic slot supports arbitrary ring depth S!):
//     - TP=2  (<= 64 CTAs, 2 ch): RS0=[0..63], AG0=[64..127] (bit-permuted)
//     - TP=4  (<= 48 CTAs, 4 ch): RS0=[0..47], RS1=[48..95], AG1=[96..143], AG0=[144..191]
//     - Tree4 (<= 64 CTAs, 3 ch): Hub {RS0=[0..63], RS1=[64..127], AG1=[128..191]};
//                                 Leaf {AG0=[128..191]}
//     - TP=8  (<= 32 CTAs, 6 ch): RS0=[0..31], RS1=[32..63], RS2=[64..95],
//                                 AG2=[96..127], AG1=[128..159], AG0=[160..191]
//
//   Inter-call monotonicity:
//     - Entry barrier (`seq0 = kU64GlobalSeq + 1`) proves all ranks finished the
//       prior collective -> all `flags[0..191] <= seq0 - 1` and `b0/b1/b2` idle.
//     - Micro-chunks `c = 0..C-1` write values `<= seq_final = seq0 + (C - 1)`.
//     - Exit barrier writes `exit_val = 2 * seq_final` on `kU64PfFree*` and stores
//       `kU64GlobalSeq = seq_final` after ALL ranks complete -> next collective
//       starts at `seq_final + 1`, strictly greater than every flag written here.
//
// ============================================================================
// Buffer Capacity & Formal WAR / Deadlock-Freedom Proofs
// ============================================================================
//   Total guaranteed capacity per staging buffer (`b0`, `b1`, `b2`):
//     `cap_bytes = 2 * half_bytes <= ring_rows * ring_dim * 4`.
//   Every CTA `bid` gets `S` disjoint 256B-aligned slots inside each buffer with
//     `nctas * S * slot_stride <= 2 * half_bytes` (verified on host for EVERY
//     buffer before launch -> OOB is mathematically impossible).
//
//   1. TP=2 (S = 3 slots: slot(k) = k % 3, ZERO xGMI-idle steady state!):
//      Prologue: push RS(0) -> p1_b0[0], signal p1.rs = seq0.
//      Iter c = 0..C-1:
//        (1) if c >= 2: wait local.ag >= c-2 (0-cycle hit; proves p1 finished p1_b0[slot(c+1)]!)
//            if c+1 < C && c >= 2: FUSED interleaved RS(c+1)->p1_b0[slot(c+1)] + Drain local_b1[slot(c-2)]->out[peer_h, c-2]
//            else if c+1 < C:      push RS(c+1) -> p1_b0[slot(c+1)]
//            else if c >= 2:       Drain local_b1[slot(c-2)] -> out[peer_h, c-2]
//            if c+1 < C: vmcnt(0), __syncthreads(), signal p1.rs = seq0 + c + 1
//        (2) wait local.rs >= c
//        (3) Reduce(c) -> p1_b1[slot(c)] + out[my_h, c], vmcnt(0), __syncthreads(), signal p1.ag = seq0 + c
//      Epilogue: if C >= 2 drain AG(C-2); drain AG(C-1).
//      WAR Proofs (note slot(c-2) == slot(c+1) mod 3!):
//        - p1_b0[slot(k)]: read by p1 in (k, 3) < p1 signals AG(k) in (k, 3)
//          < r waits AG(k) at start of (k+2, 1) < r rewrites p1_b0[slot(k)] for k+3 in (k+2, 1).
//        - p1_b1[slot(k)]: read by p1 in (k+2, 1) < p1 vmcnt(0)+sync+signals RS(k+3)
//          in (k+2, 1) < r waits RS(k+3) in (k+3, 2) < r rewrites p1_b1[slot(k)]
//          for k+3 in (k+3, 3).
//      Deadlock Proof: waits AG(c-2) from (c-2, 3) and RS(c) from (c-1, 1) —
//      strictly decreasing in lexicographic (iter, step) order.
//
//   2. TP=4 Hypercube / FullMesh (S = 4 slots: slot(k) = k & 3):
//      Prologue: push RS0(0).
//      Iter c = 0..C-1:
//        (1) if c+1 < C: push RS0(c+1) -> p1_b0[slot(c+1)], signal p1.rs0
//        (2) wait RS0(c) -> push RS1(c) -> p2_b1[slot(c)], signal p2.rs1
//        (3) if c >= 1: wait AG1(c-1) -> push AG0(c-1) sub(1-c1) -> p1_b2_ag0 + out[p2_q], signal p1.ag0
//        (4) wait RS1(c) -> Reduce(c) -> p2_b2_ag1 + p1_b2_ag0 sub(c1) + out[my_q], signal p2.ag1
//        (5) if c >= 2: wait AG0(c-2) -> Drain local_b2_ag0[slot(c-2)] -> out[other_h]
//      Epilogue: finish AG0(C-1), drain AG0(C-2) [if C>=2], drain AG0(C-1).
//      WAR Proofs:
//        - p1_b0[slot(k)]: read by p1 in (k, 4) < p1 signals RS0(k+2) in (k+1, 1) & AG0(k)
//          in (k+1, 3) < r waits both in iter k+2 < r rewrites k+4 in (k+3, 1).
//        - p2_b1[slot(k)]: read by p2 in (k, 4) < p2 signals AG1(k) < r waits in (k+1, 3)
//          < r rewrites k+4 in (k+4, 2).
//        - p2_b2_ag1[slot(k)]: read by p2 in (k+1, 3) < p2 signals RS1(k+2) in (k+2, 2)
//          < r waits in (k+2, 4) < r rewrites k+4 in (k+4, 4).
//        - p1_b2_ag0[slot(k)]: read by p1 in (k+2, 5) < p1 vmcnt(0)+signals RS0(k+4) in
//          (k+3, 1) < r waits RS0(k+4) in (k+4, 2) < r rewrites k+4 in (k+4, 4).
//
//   3. TP=4 Asymmetric Tree4 (S = 4 slots: slot(k) = k & 3):
//      Leaf: Prologue push RS0(0), [RS0(1)].
//        Iter c = 0..C-1: (1) if c+2 < C: push RS0(c+2); (2) wait AG0(c) -> Drain(c).
//      Hub:
//        Iter c = 0..C-1:
//          (1) wait RS0(c) -> push RS1(c) -> p2_b1, signal p2.rs1
//          (2) if c >= 1: wait AG1(c-1) -> forward p1_b2[sub=peer_h] + out[peer_h], signal p1.ag0
//          (3) wait RS1(c) -> Reduce(c) -> p2_b2 + p1_b2[sub=my_h] + out[my_h], signal p2.ag1
//        Epilogue: finish AG0(C-1) -> Leaf.
//      WAR & Deadlock Proofs:
//        - Leaf always leads Hub by 2 RS0 chunks -> before Leaf waits AG0(c), Leaf already
//          sent RS0(c+1), so Hub never stalls waiting for RS0(c+1) ahead of sending AG0(c).
//        - p1_b0[slot(k)]: Hub signals AG0(k) after (k, 3) < Leaf waits AG0(k) in (k, 2)
//          < Leaf rewrites k+4 in (k+2, 1).
//        - leaf_b2[slot(k)]: Leaf reads in (k, 2) < Leaf vmcnt(0)+signals RS0(k+3) in (k+1, 1)
//          < Hub waits RS0(k+3) in (k+3, 1) < Hub rewrites k+4 in (k+4, 3).
//        - p2_b1[slot(k)] & p2_b2[slot(k)]: freed by AG1(k) in (k+1, 2) and RS1(k+2) in (k+2, 3).
//
//   4. TP=8 Hypercube / Twisted-Cube / FullMesh (S = 4 slots: slot(k) = k & 3):
//      Prologue: push RS0(0).
//      Iter c = 0..C-1:
//        (1) if c+1 < C: push RS0(c+1) -> p1_b0, signal p1.rs0
//        (2) wait RS0(c) -> push RS1(c) -> p2_b1_rs1, signal p2.rs1
//        (3) if c >= 1: wait AG2(c-1) -> push AG1(c-1) -> p2_b1_ag1 + p1_b2_ag0 + out[p3_e], signal p2.ag1
//        (4) wait RS1(c) -> push RS2(c) -> p3_b2_rs2, signal p3.rs2
//        (5) if c >= 1: wait AG1(c-1) -> push AG0(c-1) -> p1_b2_ag0 + out[p2_q], signal p1.ag0
//        (6) wait RS2(c) -> Reduce(c) -> p3_b2_ag2 + p2_b1_ag1 + p1_b2_ag0 + out[my_e], signal p3.ag2
//        (7) if c >= 2: wait AG0(c-2) -> Drain local_b2_ag0[slot(c-2)] -> out[other_h]
//      Epilogue: finish AG1(C-1), AG0(C-1), drain AG0(C-2) [if C>=2], drain AG0(C-1).
//      WAR Proofs: all 6 buffers (p1_b0, p2_b1_rs1, p3_b2_rs2, p3_b2_ag2, p2_b1_ag1,
//      p1_b2_ag0) follow exact happens-before chains via RS0(k+2)/AG0(k), RS1(k+1)/AG1(k),
//      AG2(k), RS2(k+1), RS1(k+2), and RS0(k+4) respectively before slot(k) reuse at k+4.
// ============================================================================

namespace sybila_xgmi {

// ----------------------------------------------------------------------------
// Host Utilities & Flag Slot Bijections (strictly inside [0..191]!)
// ----------------------------------------------------------------------------
inline constexpr size_t pipe_align_up_256(size_t n) noexcept {
    return (n + 255ULL) & ~size_t(255ULL);
}

static inline bool host_pipe_disabled() {
    static const bool kDisabled = []() -> bool {
        const char* env = std::getenv("SYBILA_XGMI_DISABLE_PIPE");
        return (env != nullptr && env[0] == '1');
    }();
    return kDisabled;
}

// 1-to-1 bijection on [0..47] spreading bid=0..7 across 8 distinct 48B sectors (TP=4, 4 ch = 192 slots)
__device__ __forceinline__ int pipe_tp4_flag_slot(int ch, int bid) {
    return ch * 48 + ((bid & 7) * 6 + (bid >> 3));
}

// 1-to-1 bijection on [0..31] spreading bid=0..7 across 8 distinct 32B sectors (TP=8, 6 ch = 192 slots)
__device__ __forceinline__ int pipe_tp8_flag_slot(int ch, int bid) {
    return ch * 32 + (((bid & 7) << 2) | (bid >> 3));
}

// ----------------------------------------------------------------------------
// Device Micro-Chunk Bounds & Synchronization Helpers
// ----------------------------------------------------------------------------
__device__ __forceinline__ void pipe_chunk_bounds(
    int64_t cta_lo8, int64_t cta_hi8, int64_t mc_u4, int64_t c,
    int64_t& out_lo8, int64_t& out_len8
) {
    const int64_t lo = cta_lo8 + c * mc_u4;
    if (lo >= cta_hi8) {
        out_lo8  = cta_hi8;
        out_len8 = 0;
    } else {
        const int64_t rem = cta_hi8 - lo;
        out_lo8  = lo;
        out_len8 = (rem < mc_u4) ? rem : mc_u4;
    }
}

__device__ __forceinline__ void pipe_signal_cta(
    uint64_t* peer_flags, int fslot, uint64_t target, int tid, bool hs
) {
    wave_drain_vmcnt();
    __syncthreads();
    if (tid == 0) xgmi_signal_uc64(&peer_flags[fslot], target, hs);
}

__device__ __forceinline__ void pipe_wait_cta(
    const uint64_t* local_flags, int fslot, uint64_t target, int tid, bool hs
) {
    if (tid == 0) xgmi_wait_ge_uc64(&local_flags[fslot], target, hs);
    __syncthreads();
}

// ----------------------------------------------------------------------------
// Vectorized 16B Streaming Compute / Transfer Micro-Helpers (0 VGPR Spills!)
// ----------------------------------------------------------------------------

// RS0 Push: 4x-unrolled nontemporal load on partial_in -> coalesced remote store!
template <bool BF16_HOP0>
__device__ __forceinline__ void pipe_push_rs0_slice(
    uint8_t* __restrict__ dst_bytes,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    int64_t slice_base_elems, int64_t c_lo8, int64_t len8, int tid
) {
    if constexpr (BF16_HOP0) {
        (void)in_is_f32;
        (void)extra_bf16;
        (void)extra_before_ar;
        const uint4* src_u4 =
            reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + slice_base_elems) + c_lo8;
        uint4* dst_u4 = reinterpret_cast<uint4*>(dst_bytes);
        int64_t i = tid;
        for (; i + 3 * 256 < len8; i += 4 * 256) {
            const uint4 a0 = glc_load_u4(&src_u4[i + 0 * 256]);
            const uint4 a1 = glc_load_u4(&src_u4[i + 1 * 256]);
            const uint4 a2 = glc_load_u4(&src_u4[i + 2 * 256]);
            const uint4 a3 = glc_load_u4(&src_u4[i + 3 * 256]);
            glc_slc_store_u4(&dst_u4[i + 0 * 256], a0);
            glc_slc_store_u4(&dst_u4[i + 1 * 256], a1);
            glc_slc_store_u4(&dst_u4[i + 2 * 256], a2);
            glc_slc_store_u4(&dst_u4[i + 3 * 256], a3);
        }
        for (; i < len8; i += 256) {
            glc_slc_store_u4(&dst_u4[i], glc_load_u4(&src_u4[i]));
        }
    } else {
        float* dst_f = reinterpret_cast<float*>(dst_bytes);
        for (int64_t i = tid; i < len8; i += 256) {
            float v[8];
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, slice_base_elems, c_lo8 + i, v);
            store_f32_8_uc(dst_f, 0, i, v);
        }
    }
}

// Local AG Drain: 4x-unrolled nontemporal load -> out_bf16 (with hoisted !extra_after fastpath!)
__device__ __forceinline__ void pipe_drain_u4_to_out(
    uint4* __restrict__ out_u4,
    const uint4* __restrict__ src_nt_u4,
    const uint4* __restrict__ ex_u4_all,
    int64_t dst_off8, int64_t len8, bool extra_after, int tid
) {
    if (!extra_after) {
        int64_t i = tid;
        for (; i + 3 * 256 < len8; i += 4 * 256) {
            const uint4 u0 = glc_load_u4(&src_nt_u4[i + 0 * 256]);
            const uint4 u1 = glc_load_u4(&src_nt_u4[i + 1 * 256]);
            const uint4 u2 = glc_load_u4(&src_nt_u4[i + 2 * 256]);
            const uint4 u3 = glc_load_u4(&src_nt_u4[i + 3 * 256]);
            out_u4[dst_off8 + i + 0 * 256] = u0;
            out_u4[dst_off8 + i + 1 * 256] = u1;
            out_u4[dst_off8 + i + 2 * 256] = u2;
            out_u4[dst_off8 + i + 3 * 256] = u3;
        }
        for (; i < len8; i += 256) {
            out_u4[dst_off8 + i] = glc_load_u4(&src_nt_u4[i]);
        }
    } else {
        int64_t i = tid;
        for (; i + 256 < len8; i += 2 * 256) {
            const uint4 u0 = glc_load_u4(&src_nt_u4[i + 0 * 256]);
            const uint4 u1 = glc_load_u4(&src_nt_u4[i + 1 * 256]);
            const uint4 e0 = ex_u4_all[dst_off8 + i + 0 * 256];
            const uint4 e1 = ex_u4_all[dst_off8 + i + 1 * 256];
            out_u4[dst_off8 + i + 0 * 256] = add_extra_after_u4(u0, e0);
            out_u4[dst_off8 + i + 1 * 256] = add_extra_after_u4(u1, e1);
        }
        for (; i < len8; i += 256) {
            out_u4[dst_off8 + i] = add_extra_after_u4(glc_load_u4(&src_nt_u4[i]), ex_u4_all[dst_off8 + i]);
        }
    }
}

// Forward 1->1: reads remote NT u4, writes pure AR to 1 remote peer (TX-first!) + local out_bf16
__device__ __forceinline__ void pipe_forward_1_to_1(
    uint4* __restrict__ dst_peer_u4,
    uint4* __restrict__ out_u4,
    const uint4* __restrict__ src_nt_u4,
    const uint4* __restrict__ ex_u4_all,
    int64_t dst_off8, int64_t len8, bool extra_after, int tid
) {
    if (!extra_after) {
        int64_t i = tid;
        for (; i + 3 * 256 < len8; i += 4 * 256) {
            const uint4 u0 = glc_load_u4(&src_nt_u4[i + 0 * 256]);
            const uint4 u1 = glc_load_u4(&src_nt_u4[i + 1 * 256]);
            const uint4 u2 = glc_load_u4(&src_nt_u4[i + 2 * 256]);
            const uint4 u3 = glc_load_u4(&src_nt_u4[i + 3 * 256]);
            glc_slc_store_u4(&dst_peer_u4[i + 0 * 256], u0);
            glc_slc_store_u4(&dst_peer_u4[i + 1 * 256], u1);
            glc_slc_store_u4(&dst_peer_u4[i + 2 * 256], u2);
            glc_slc_store_u4(&dst_peer_u4[i + 3 * 256], u3);
            out_u4[dst_off8 + i + 0 * 256] = u0;
            out_u4[dst_off8 + i + 1 * 256] = u1;
            out_u4[dst_off8 + i + 2 * 256] = u2;
            out_u4[dst_off8 + i + 3 * 256] = u3;
        }
        for (; i < len8; i += 256) {
            const uint4 u = glc_load_u4(&src_nt_u4[i]);
            glc_slc_store_u4(&dst_peer_u4[i], u);
            out_u4[dst_off8 + i] = u;
        }
    } else {
        int64_t i = tid;
        for (; i + 256 < len8; i += 2 * 256) {
            const uint4 u0 = glc_load_u4(&src_nt_u4[i + 0 * 256]);
            const uint4 u1 = glc_load_u4(&src_nt_u4[i + 1 * 256]);
            const uint4 e0 = ex_u4_all[dst_off8 + i + 0 * 256];
            const uint4 e1 = ex_u4_all[dst_off8 + i + 1 * 256];
            glc_slc_store_u4(&dst_peer_u4[i + 0 * 256], u0);
            glc_slc_store_u4(&dst_peer_u4[i + 1 * 256], u1);
            out_u4[dst_off8 + i + 0 * 256] = add_extra_after_u4(u0, e0);
            out_u4[dst_off8 + i + 1 * 256] = add_extra_after_u4(u1, e1);
        }
        for (; i < len8; i += 256) {
            const uint4 u = glc_load_u4(&src_nt_u4[i]);
            glc_slc_store_u4(&dst_peer_u4[i], u);
            out_u4[dst_off8 + i] = add_extra_after_u4(u, ex_u4_all[dst_off8 + i]);
        }
    }
}

// Forward 1->2: reads remote NT u4, writes pure AR to 2 remote peers + local out_bf16 (TP=8 AG1)
__device__ __forceinline__ void pipe_forward_1_to_2(
    uint4* __restrict__ dst_peer_a_u4,
    uint4* __restrict__ dst_peer_b_u4,
    uint4* __restrict__ out_u4,
    const uint4* __restrict__ src_nt_u4,
    const uint4* __restrict__ ex_u4_all,
    int64_t dst_off8, int64_t len8, bool extra_after, int tid
) {
    if (!extra_after) {
        int64_t i = tid;
        for (; i + 3 * 256 < len8; i += 4 * 256) {
            const uint4 u0 = glc_load_u4(&src_nt_u4[i + 0 * 256]);
            const uint4 u1 = glc_load_u4(&src_nt_u4[i + 1 * 256]);
            const uint4 u2 = glc_load_u4(&src_nt_u4[i + 2 * 256]);
            const uint4 u3 = glc_load_u4(&src_nt_u4[i + 3 * 256]);
            glc_slc_store_u4(&dst_peer_a_u4[i + 0 * 256], u0);
            glc_slc_store_u4(&dst_peer_b_u4[i + 0 * 256], u0);
            glc_slc_store_u4(&dst_peer_a_u4[i + 1 * 256], u1);
            glc_slc_store_u4(&dst_peer_b_u4[i + 1 * 256], u1);
            glc_slc_store_u4(&dst_peer_a_u4[i + 2 * 256], u2);
            glc_slc_store_u4(&dst_peer_b_u4[i + 2 * 256], u2);
            glc_slc_store_u4(&dst_peer_a_u4[i + 3 * 256], u3);
            glc_slc_store_u4(&dst_peer_b_u4[i + 3 * 256], u3);
            out_u4[dst_off8 + i + 0 * 256] = u0;
            out_u4[dst_off8 + i + 1 * 256] = u1;
            out_u4[dst_off8 + i + 2 * 256] = u2;
            out_u4[dst_off8 + i + 3 * 256] = u3;
        }
        for (; i < len8; i += 256) {
            const uint4 u = glc_load_u4(&src_nt_u4[i]);
            glc_slc_store_u4(&dst_peer_a_u4[i], u);
            glc_slc_store_u4(&dst_peer_b_u4[i], u);
            out_u4[dst_off8 + i] = u;
        }
    } else {
        for (int64_t i = tid; i < len8; i += 256) {
            const uint4 u = glc_load_u4(&src_nt_u4[i]);
            glc_slc_store_u4(&dst_peer_a_u4[i], u);
            glc_slc_store_u4(&dst_peer_b_u4[i], u);
            out_u4[dst_off8 + i] = add_extra_after_u4(u, ex_u4_all[dst_off8 + i]);
        }
    }
}

// Helper: exact FP32 reduce of two BF16 uint4 vectors -> packed BF16 uint4
__device__ __forceinline__ uint4 pipe_reduce2_bf16_u4(uint4 a, uint4 b, bool lt1) {
    float mv[8], pv[8];
    unpack_u4_bf16_to_f32(a, mv);
    unpack_u4_bf16_to_f32(b, pv);
    #pragma unroll
    for (int k = 0; k < 8; ++k) mv[k] = det_add(mv[k], pv[k], lt1);
    return pack_f32_to_u4_bf16(mv);
}

// TP=2 Fused Reduce + Dual-Write (4x-unrolled TX-first AG push + local out_bf16 write!)
template <bool BF16_HOP0>
__device__ __forceinline__ void pipe_tp2_reduce_ag(
    uint4* __restrict__ pb1_u4,
    uint4* __restrict__ out_u4,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    bool extra_after, const uint4* __restrict__ ex_u4_all,
    const uint8_t* __restrict__ lb0_bytes,
    int64_t my_half_elems, int64_t dst_off8, int64_t c_lo8, int64_t len8,
    bool lt1, int tid
) {
    if constexpr (BF16_HOP0) {
        (void)in_is_f32;
        (void)extra_bf16;
        (void)extra_before_ar;
        const uint4* src_u4 =
            reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + my_half_elems) + c_lo8;
        const uint4* peer_u4 = reinterpret_cast<const uint4*>(lb0_bytes);
        if (!extra_after) {
            int64_t i = tid;
            for (; i + 3 * 256 < len8; i += 4 * 256) {
                const uint4 m0 = glc_load_u4(&src_u4[i + 0 * 256]);
                const uint4 p0 = glc_load_u4(&peer_u4[i + 0 * 256]);
                const uint4 m1 = glc_load_u4(&src_u4[i + 1 * 256]);
                const uint4 p1 = glc_load_u4(&peer_u4[i + 1 * 256]);
                const uint4 m2 = glc_load_u4(&src_u4[i + 2 * 256]);
                const uint4 p2 = glc_load_u4(&peer_u4[i + 2 * 256]);
                const uint4 m3 = glc_load_u4(&src_u4[i + 3 * 256]);
                const uint4 p3 = glc_load_u4(&peer_u4[i + 3 * 256]);

                const uint4 o0 = pipe_reduce2_bf16_u4(m0, p0, lt1);
                glc_slc_store_u4(&pb1_u4[i + 0 * 256], o0);
                out_u4[dst_off8 + i + 0 * 256] = o0;

                const uint4 o1 = pipe_reduce2_bf16_u4(m1, p1, lt1);
                glc_slc_store_u4(&pb1_u4[i + 1 * 256], o1);
                out_u4[dst_off8 + i + 1 * 256] = o1;

                const uint4 o2 = pipe_reduce2_bf16_u4(m2, p2, lt1);
                glc_slc_store_u4(&pb1_u4[i + 2 * 256], o2);
                out_u4[dst_off8 + i + 2 * 256] = o2;

                const uint4 o3 = pipe_reduce2_bf16_u4(m3, p3, lt1);
                glc_slc_store_u4(&pb1_u4[i + 3 * 256], o3);
                out_u4[dst_off8 + i + 3 * 256] = o3;
            }
            for (; i < len8; i += 256) {
                const uint4 o = pipe_reduce2_bf16_u4(glc_load_u4(&src_u4[i]), glc_load_u4(&peer_u4[i]), lt1);
                glc_slc_store_u4(&pb1_u4[i], o);
                out_u4[dst_off8 + i] = o;
            }
        } else {
            int64_t i = tid;
            for (; i + 256 < len8; i += 2 * 256) {
                const uint4 m0 = glc_load_u4(&src_u4[i + 0 * 256]);
                const uint4 p0 = glc_load_u4(&peer_u4[i + 0 * 256]);
                const uint4 e0 = ex_u4_all[dst_off8 + i + 0 * 256];
                const uint4 m1 = glc_load_u4(&src_u4[i + 1 * 256]);
                const uint4 p1 = glc_load_u4(&peer_u4[i + 1 * 256]);
                const uint4 e1 = ex_u4_all[dst_off8 + i + 1 * 256];

                const uint4 o0 = pipe_reduce2_bf16_u4(m0, p0, lt1);
                glc_slc_store_u4(&pb1_u4[i + 0 * 256], o0);
                out_u4[dst_off8 + i + 0 * 256] = add_extra_after_u4(o0, e0);

                const uint4 o1 = pipe_reduce2_bf16_u4(m1, p1, lt1);
                glc_slc_store_u4(&pb1_u4[i + 1 * 256], o1);
                out_u4[dst_off8 + i + 1 * 256] = add_extra_after_u4(o1, e1);
            }
            for (; i < len8; i += 256) {
                const uint4 o = pipe_reduce2_bf16_u4(glc_load_u4(&src_u4[i]), glc_load_u4(&peer_u4[i]), lt1);
                glc_slc_store_u4(&pb1_u4[i], o);
                out_u4[dst_off8 + i] = add_extra_after_u4(o, ex_u4_all[dst_off8 + i]);
            }
        }
    } else {
        const float* peer_f = reinterpret_cast<const float*>(lb0_bytes);
        for (int64_t i = tid; i < len8; i += 256) {
            float mv[8], pv[8];
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, my_half_elems, c_lo8 + i, mv);
            load_f32_8_glc(peer_f, 0, i, pv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) mv[k] = det_add(mv[k], pv[k], lt1);
            const uint4 ar_u4 = pack_f32_to_u4_bf16(mv);
            glc_slc_store_u4(&pb1_u4[i], ar_u4);
            out_u4[dst_off8 + i] = extra_after ? add_extra_after_u4(ar_u4, ex_u4_all[dst_off8 + i]) : ar_u4;
        }
    }
}

// RS1 (TP=4 Cube / Tree4 Hub / TP=8): reduce (partial_in + lb0_sub) in FP32 -> store FP32 to p2_b1
template <bool BF16_HOP0>
__device__ __forceinline__ void pipe_rs1_reduce_push(
    float* __restrict__ dst_f32,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const uint8_t* __restrict__ lb0_sub_bytes,
    int64_t slice_base_elems, int64_t c_lo8, int64_t len8,
    bool lt1, int tid
) {
    if constexpr (BF16_HOP0) {
        (void)in_is_f32;
        (void)extra_bf16;
        (void)extra_before_ar;
        const uint4* src_u4 =
            reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + slice_base_elems) + c_lo8;
        const uint4* peer_u4 = reinterpret_cast<const uint4*>(lb0_sub_bytes);
        int64_t i = tid;
        for (; i + 256 < len8; i += 2 * 256) {
            const uint4 m0 = glc_load_u4(&src_u4[i + 0 * 256]);
            const uint4 p0 = glc_load_u4(&peer_u4[i + 0 * 256]);
            const uint4 m1 = glc_load_u4(&src_u4[i + 1 * 256]);
            const uint4 p1 = glc_load_u4(&peer_u4[i + 1 * 256]);

            float mv[8], pv[8];
            unpack_u4_bf16_to_f32(m0, mv);
            unpack_u4_bf16_to_f32(p0, pv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) mv[k] = det_add(mv[k], pv[k], lt1);
            store_f32_8_uc(dst_f32, 0, i + 0 * 256, mv);

            unpack_u4_bf16_to_f32(m1, mv);
            unpack_u4_bf16_to_f32(p1, pv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) mv[k] = det_add(mv[k], pv[k], lt1);
            store_f32_8_uc(dst_f32, 0, i + 1 * 256, mv);
        }
        for (; i < len8; i += 256) {
            float mv[8], pv[8];
            unpack_u4_bf16_to_f32(glc_load_u4(&src_u4[i]), mv);
            unpack_u4_bf16_to_f32(glc_load_u4(&peer_u4[i]), pv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) mv[k] = det_add(mv[k], pv[k], lt1);
            store_f32_8_uc(dst_f32, 0, i, mv);
        }
    } else {
        const float* peer_f = reinterpret_cast<const float*>(lb0_sub_bytes);
        for (int64_t i = tid; i < len8; i += 256) {
            float mv[8], pv[8];
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, slice_base_elems, c_lo8 + i, mv);
            load_f32_8_glc(peer_f, 0, i, pv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) mv[k] = det_add(mv[k], pv[k], lt1);
            store_f32_8_uc(dst_f32, 0, i, mv);
        }
    }
}

// TP=4 Cube & Tree4 Hub Reduce + Dual-Link AG Push (writes p2_b2 AND p1_b2 AND local out_bf16 in 1 pass!)
template <bool BF16_HOP0>
__device__ __forceinline__ void pipe_tp4_reduce_dual_ag(
    uint4* __restrict__ pb2_p2_u4,
    uint4* __restrict__ pb2_p1_sub_u4,
    uint4* __restrict__ out_u4,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    bool extra_after, const uint4* __restrict__ ex_u4_all,
    const uint8_t* __restrict__ lb0_sub_bytes,
    const float* __restrict__ lb1_f32,
    int64_t slice_base_elems, int64_t dst_off8, int64_t c_lo8, int64_t len8,
    bool lt1, bool lt2, int tid
) {
    if constexpr (BF16_HOP0) {
        (void)in_is_f32;
        (void)extra_bf16;
        (void)extra_before_ar;
        const uint4* src_u4 =
            reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + slice_base_elems) + c_lo8;
        const uint4* peer0_u4 = reinterpret_cast<const uint4*>(lb0_sub_bytes);
        if (!extra_after) {
            int64_t i = tid;
            for (; i + 256 < len8; i += 2 * 256) {
                const uint4 m0 = glc_load_u4(&src_u4[i + 0 * 256]);
                const uint4 q0 = glc_load_u4(&peer0_u4[i + 0 * 256]);
                float p1_0[8], p1_1[8];
                load_f32_8_glc(lb1_f32, 0, i + 0 * 256, p1_0);
                const uint4 m1 = glc_load_u4(&src_u4[i + 1 * 256]);
                const uint4 q1 = glc_load_u4(&peer0_u4[i + 1 * 256]);
                load_f32_8_glc(lb1_f32, 0, i + 1 * 256, p1_1);

                float mv[8], pv[8];
                unpack_u4_bf16_to_f32(m0, mv);
                unpack_u4_bf16_to_f32(q0, pv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) mv[k] = det_add(det_add(mv[k], pv[k], lt1), p1_0[k], lt2);
                const uint4 o0 = pack_f32_to_u4_bf16(mv);
                glc_slc_store_u4(&pb2_p2_u4[i + 0 * 256], o0);
                glc_slc_store_u4(&pb2_p1_sub_u4[i + 0 * 256], o0);
                out_u4[dst_off8 + i + 0 * 256] = o0;

                unpack_u4_bf16_to_f32(m1, mv);
                unpack_u4_bf16_to_f32(q1, pv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) mv[k] = det_add(det_add(mv[k], pv[k], lt1), p1_1[k], lt2);
                const uint4 o1 = pack_f32_to_u4_bf16(mv);
                glc_slc_store_u4(&pb2_p2_u4[i + 1 * 256], o1);
                glc_slc_store_u4(&pb2_p1_sub_u4[i + 1 * 256], o1);
                out_u4[dst_off8 + i + 1 * 256] = o1;
            }
            for (; i < len8; i += 256) {
                float mv[8], p0[8], p1[8];
                unpack_u4_bf16_to_f32(glc_load_u4(&src_u4[i]), mv);
                unpack_u4_bf16_to_f32(glc_load_u4(&peer0_u4[i]), p0);
                load_f32_8_glc(lb1_f32, 0, i, p1);
                #pragma unroll
                for (int k = 0; k < 8; ++k) mv[k] = det_add(det_add(mv[k], p0[k], lt1), p1[k], lt2);
                const uint4 o = pack_f32_to_u4_bf16(mv);
                glc_slc_store_u4(&pb2_p2_u4[i], o);
                glc_slc_store_u4(&pb2_p1_sub_u4[i], o);
                out_u4[dst_off8 + i] = o;
            }
        } else {
            for (int64_t i = tid; i < len8; i += 256) {
                float mv[8], p0[8], p1[8];
                unpack_u4_bf16_to_f32(glc_load_u4(&src_u4[i]), mv);
                unpack_u4_bf16_to_f32(glc_load_u4(&peer0_u4[i]), p0);
                load_f32_8_glc(lb1_f32, 0, i, p1);
                #pragma unroll
                for (int k = 0; k < 8; ++k) mv[k] = det_add(det_add(mv[k], p0[k], lt1), p1[k], lt2);
                const uint4 o = pack_f32_to_u4_bf16(mv);
                glc_slc_store_u4(&pb2_p2_u4[i], o);
                glc_slc_store_u4(&pb2_p1_sub_u4[i], o);
                out_u4[dst_off8 + i] = add_extra_after_u4(o, ex_u4_all[dst_off8 + i]);
            }
        }
    } else {
        const float* peer0_f = reinterpret_cast<const float*>(lb0_sub_bytes);
        for (int64_t i = tid; i < len8; i += 256) {
            float mv[8], p0[8], p1[8];
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, slice_base_elems, c_lo8 + i, mv);
            load_f32_8_glc(peer0_f, 0, i, p0);
            load_f32_8_glc(lb1_f32, 0, i, p1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) mv[k] = det_add(det_add(mv[k], p0[k], lt1), p1[k], lt2);
            const uint4 o = pack_f32_to_u4_bf16(mv);
            glc_slc_store_u4(&pb2_p2_u4[i], o);
            glc_slc_store_u4(&pb2_p1_sub_u4[i], o);
            out_u4[dst_off8 + i] = extra_after ? add_extra_after_u4(o, ex_u4_all[dst_off8 + i]) : o;
        }
    }
}

// TP=8 RS2: reduce (partial_in + lb0_sub + lb1_rs1_sub) in FP32 -> store FP32 to p3_b2_rs2
template <bool BF16_HOP0>
__device__ __forceinline__ void pipe_tp8_rs2_reduce_push(
    float* __restrict__ dst_f32,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    const uint8_t* __restrict__ lb0_sub_bytes,
    const float* __restrict__ lb1_rs1_sub_f32,
    int64_t slice_base_elems, int64_t c_lo8, int64_t len8,
    bool lt1, bool lt2, int tid
) {
    if constexpr (BF16_HOP0) {
        (void)in_is_f32;
        (void)extra_bf16;
        (void)extra_before_ar;
        const uint4* src_u4 =
            reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + slice_base_elems) + c_lo8;
        const uint4* peer0_u4 = reinterpret_cast<const uint4*>(lb0_sub_bytes);
        int64_t i = tid;
        for (; i + 256 < len8; i += 2 * 256) {
            const uint4 m0 = glc_load_u4(&src_u4[i + 0 * 256]);
            const uint4 q0 = glc_load_u4(&peer0_u4[i + 0 * 256]);
            float p1_0[8], p1_1[8];
            load_f32_8_glc(lb1_rs1_sub_f32, 0, i + 0 * 256, p1_0);
            const uint4 m1 = glc_load_u4(&src_u4[i + 1 * 256]);
            const uint4 q1 = glc_load_u4(&peer0_u4[i + 1 * 256]);
            load_f32_8_glc(lb1_rs1_sub_f32, 0, i + 1 * 256, p1_1);

            float mv[8], pv[8];
            unpack_u4_bf16_to_f32(m0, mv);
            unpack_u4_bf16_to_f32(q0, pv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) mv[k] = det_add(det_add(mv[k], pv[k], lt1), p1_0[k], lt2);
            store_f32_8_uc(dst_f32, 0, i + 0 * 256, mv);

            unpack_u4_bf16_to_f32(m1, mv);
            unpack_u4_bf16_to_f32(q1, pv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) mv[k] = det_add(det_add(mv[k], pv[k], lt1), p1_1[k], lt2);
            store_f32_8_uc(dst_f32, 0, i + 1 * 256, mv);
        }
        for (; i < len8; i += 256) {
            float mv[8], p0[8], p1[8];
            unpack_u4_bf16_to_f32(glc_load_u4(&src_u4[i]), mv);
            unpack_u4_bf16_to_f32(glc_load_u4(&peer0_u4[i]), p0);
            load_f32_8_glc(lb1_rs1_sub_f32, 0, i, p1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) mv[k] = det_add(det_add(mv[k], p0[k], lt1), p1[k], lt2);
            store_f32_8_uc(dst_f32, 0, i, mv);
        }
    } else {
        const float* peer0_f = reinterpret_cast<const float*>(lb0_sub_bytes);
        for (int64_t i = tid; i < len8; i += 256) {
            float mv[8], p0[8], p1[8];
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, slice_base_elems, c_lo8 + i, mv);
            load_f32_8_glc(peer0_f, 0, i, p0);
            load_f32_8_glc(lb1_rs1_sub_f32, 0, i, p1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) mv[k] = det_add(det_add(mv[k], p0[k], lt1), p1[k], lt2);
            store_f32_8_uc(dst_f32, 0, i, mv);
        }
    }
}

// Fused TP=2 RS(c+1) Push + AG(c-2) Drain (eliminates xGMI-idle HBM phase completely!)
template <bool BF16_HOP0>
__device__ __forceinline__ void pipe_tp2_fused_rs_and_drain(
    uint8_t* __restrict__ pb0_dst_bytes,
    uint4* __restrict__ out_u4,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    bool extra_after, const uint4* __restrict__ ex_u4_all,
    const uint4* __restrict__ lb1_src_u4,
    int64_t peer_half_elems, int64_t rs_lo8, int64_t rs_len8,
    int64_t drain_dst_off8, int64_t drain_len8, int tid
) {
    if constexpr (BF16_HOP0) {
        (void)in_is_f32;
        (void)extra_bf16;
        (void)extra_before_ar;
        const uint4* src_u4 =
            reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + peer_half_elems) + rs_lo8;
        uint4* dst_u4 = reinterpret_cast<uint4*>(pb0_dst_bytes);
        const int64_t common = (rs_len8 < drain_len8) ? rs_len8 : drain_len8;
        if (!extra_after) {
            int64_t i = tid;
            for (; i + 3 * 256 < common; i += 4 * 256) {
                const uint4 a0 = glc_load_u4(&src_u4[i + 0 * 256]);
                const uint4 a1 = glc_load_u4(&src_u4[i + 1 * 256]);
                const uint4 a2 = glc_load_u4(&src_u4[i + 2 * 256]);
                const uint4 a3 = glc_load_u4(&src_u4[i + 3 * 256]);
                const uint4 d0 = glc_load_u4(&lb1_src_u4[i + 0 * 256]);
                const uint4 d1 = glc_load_u4(&lb1_src_u4[i + 1 * 256]);
                const uint4 d2 = glc_load_u4(&lb1_src_u4[i + 2 * 256]);
                const uint4 d3 = glc_load_u4(&lb1_src_u4[i + 3 * 256]);
                glc_slc_store_u4(&dst_u4[i + 0 * 256], a0);
                glc_slc_store_u4(&dst_u4[i + 1 * 256], a1);
                glc_slc_store_u4(&dst_u4[i + 2 * 256], a2);
                glc_slc_store_u4(&dst_u4[i + 3 * 256], a3);
                out_u4[drain_dst_off8 + i + 0 * 256] = d0;
                out_u4[drain_dst_off8 + i + 1 * 256] = d1;
                out_u4[drain_dst_off8 + i + 2 * 256] = d2;
                out_u4[drain_dst_off8 + i + 3 * 256] = d3;
            }
            for (; i < common; i += 256) {
                const uint4 a = glc_load_u4(&src_u4[i]);
                const uint4 d = glc_load_u4(&lb1_src_u4[i]);
                glc_slc_store_u4(&dst_u4[i], a);
                out_u4[drain_dst_off8 + i] = d;
            }
            for (int64_t j = common + tid; j < rs_len8; j += 256) {
                glc_slc_store_u4(&dst_u4[j], glc_load_u4(&src_u4[j]));
            }
            for (int64_t j = common + tid; j < drain_len8; j += 256) {
                out_u4[drain_dst_off8 + j] = glc_load_u4(&lb1_src_u4[j]);
            }
        } else {
            int64_t i = tid;
            for (; i + 256 < common; i += 2 * 256) {
                const uint4 a0 = glc_load_u4(&src_u4[i + 0 * 256]);
                const uint4 a1 = glc_load_u4(&src_u4[i + 1 * 256]);
                const uint4 d0 = glc_load_u4(&lb1_src_u4[i + 0 * 256]);
                const uint4 d1 = glc_load_u4(&lb1_src_u4[i + 1 * 256]);
                const uint4 e0 = ex_u4_all[drain_dst_off8 + i + 0 * 256];
                const uint4 e1 = ex_u4_all[drain_dst_off8 + i + 1 * 256];
                glc_slc_store_u4(&dst_u4[i + 0 * 256], a0);
                glc_slc_store_u4(&dst_u4[i + 1 * 256], a1);
                out_u4[drain_dst_off8 + i + 0 * 256] = add_extra_after_u4(d0, e0);
                out_u4[drain_dst_off8 + i + 1 * 256] = add_extra_after_u4(d1, e1);
            }
            for (; i < common; i += 256) {
                const uint4 a = glc_load_u4(&src_u4[i]);
                const uint4 d = glc_load_u4(&lb1_src_u4[i]);
                glc_slc_store_u4(&dst_u4[i], a);
                out_u4[drain_dst_off8 + i] = add_extra_after_u4(d, ex_u4_all[drain_dst_off8 + i]);
            }
            for (int64_t j = common + tid; j < rs_len8; j += 256) {
                glc_slc_store_u4(&dst_u4[j], glc_load_u4(&src_u4[j]));
            }
            for (int64_t j = common + tid; j < drain_len8; j += 256) {
                out_u4[drain_dst_off8 + j] =
                    add_extra_after_u4(glc_load_u4(&lb1_src_u4[j]), ex_u4_all[drain_dst_off8 + j]);
            }
        }
    } else {
        pipe_push_rs0_slice<false>(
            pb0_dst_bytes, partial_in, in_is_f32, extra_bf16, extra_before_ar,
            peer_half_elems, rs_lo8, rs_len8, tid);
        pipe_drain_u4_to_out(out_u4, lb1_src_u4, ex_u4_all, drain_dst_off8, drain_len8, extra_after, tid);
    }
}

// TP=8 Reduce + Triple-Link AG Push (p3_b2_ag2 + p2_b1_ag1 + p1_b2_ag0 + local out_bf16 in 1 pass!)
template <bool BF16_HOP0>
__device__ __forceinline__ void pipe_tp8_reduce_triple_ag(
    uint4* __restrict__ p3_ag2_u4,
    uint4* __restrict__ p2_ag1_sub_u4,
    uint4* __restrict__ p1_ag0_sub_u4,
    uint4* __restrict__ out_u4,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    bool extra_after, const uint4* __restrict__ ex_u4_all,
    const uint8_t* __restrict__ lb0_sub_bytes,
    const float* __restrict__ lb1_rs1_sub_f32,
    const float* __restrict__ lb2_rs2_f32,
    int64_t slice_base_elems, int64_t dst_off8, int64_t c_lo8, int64_t len8,
    bool lt1, bool lt2, bool lt3, int tid
) {
    if constexpr (BF16_HOP0) {
        (void)in_is_f32;
        (void)extra_bf16;
        (void)extra_before_ar;
        const uint4* src_u4 =
            reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(partial_in) + slice_base_elems) + c_lo8;
        const uint4* peer0_u4 = reinterpret_cast<const uint4*>(lb0_sub_bytes);
        for (int64_t i = tid; i < len8; i += 256) {
            // Issue all 6 global_load_dwordx4 instructions concurrently before unpacking!
            const uint4 m_raw  = glc_load_u4(&src_u4[i]);
            const uint4 p0_raw = glc_load_u4(&peer0_u4[i]);
            float p1[8], p2[8];
            load_f32_8_glc(lb1_rs1_sub_f32, 0, i, p1);
            load_f32_8_glc(lb2_rs2_f32, 0, i, p2);
            float mv[8], p0[8];
            unpack_u4_bf16_to_f32(m_raw, mv);
            unpack_u4_bf16_to_f32(p0_raw, p0);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                mv[k] = det_add(det_add(det_add(mv[k], p0[k], lt1), p1[k], lt2), p2[k], lt3);
            }
            const uint4 o = pack_f32_to_u4_bf16(mv);
            glc_slc_store_u4(&p3_ag2_u4[i], o);
            glc_slc_store_u4(&p2_ag1_sub_u4[i], o);
            glc_slc_store_u4(&p1_ag0_sub_u4[i], o);
            out_u4[dst_off8 + i] = extra_after ? add_extra_after_u4(o, ex_u4_all[dst_off8 + i]) : o;
        }
    } else {
        const float* peer0_f = reinterpret_cast<const float*>(lb0_sub_bytes);
        for (int64_t i = tid; i < len8; i += 256) {
            float mv[8], p0[8], p1[8], p2[8];
            load_local_8(partial_in, in_is_f32, extra_bf16, extra_before_ar, slice_base_elems, c_lo8 + i, mv);
            load_f32_8_glc(peer0_f, 0, i, p0);
            load_f32_8_glc(lb1_rs1_sub_f32, 0, i, p1);
            load_f32_8_glc(lb2_rs2_f32, 0, i, p2);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                mv[k] = det_add(det_add(det_add(mv[k], p0[k], lt1), p1[k], lt2), p2[k], lt3);
            }
            const uint4 o = pack_f32_to_u4_bf16(mv);
            glc_slc_store_u4(&p3_ag2_u4[i], o);
            glc_slc_store_u4(&p2_ag1_sub_u4[i], o);
            glc_slc_store_u4(&p1_ag0_sub_u4[i], o);
            out_u4[dst_off8 + i] = extra_after ? add_extra_after_u4(o, ex_u4_all[dst_off8 + i]) : o;
        }
    }
}

// ============================================================================
// 1. TP=2 Overlapped Triple-Buffered Micro-Chunk Pipelined RS+AG (S=3, <=64 CTAs)
// ============================================================================
template <bool BF16_HOP0>
__global__ __launch_bounds__(256)
void xgmi_ar_rsag_pipe_tp2_kernel(
    uint8_t* __restrict__ local_b0, uint8_t* __restrict__ local_b1,
    uint8_t* __restrict__ p1_b0,    uint8_t* __restrict__ p1_b1,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags,
    uint64_t* __restrict__ seq_counter_dev,
    uint32_t lt_mask, int32_t c0,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    uint4* __restrict__ out_bf16_u4,
    int64_t half8, int64_t mc_u4, int64_t num_chunks,
    size_t b0_slot_stride, size_t b1_slot_stride
) {
    __shared__ uint64_t s_seq0;
    const int tid   = int(threadIdx.x);
    const int bid   = int(blockIdx.x);
    const int nctas = int(gridDim.x);
    const bool hs   = (lt_mask & kLtHostStaged) != 0u;
    const bool lt1  = (lt_mask & 1u) != 0u;

    if (tid == 0) {
        s_seq0 = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    }
    __syncthreads();
    const uint64_t seq0 = s_seq0;

    xgmi_pf_entry_barrier<2>(local_flags, p1_flags, local_flags, local_flags, seq0, static_cast<uint32_t>(nctas), hs);

    const bool extra_after = (!extra_before_ar && extra_bf16 != nullptr);
    const uint4* ex_u4_all = reinterpret_cast<const uint4*>(extra_bf16);

    const int64_t half_elems      = half8 << 3;
    const int64_t my_half_elems   = c0 ? half_elems : 0LL;
    const int64_t peer_half_elems = c0 ? 0LL : half_elems;
    const int64_t my_half8        = c0 ? half8 : 0LL;
    const int64_t peer_half8      = c0 ? 0LL : half8;

    const int64_t cta_lo8 = (int64_t(bid) * half8) / nctas;
    const int64_t cta_hi8 = (int64_t(bid + 1) * half8) / nctas;

    const int f_rs = kU64Data0 + cta_flag_slot(bid);
    const int f_ag = kU64Data1 + cta_flag_slot(bid);

    uint8_t* const lb0_cta = local_b0 + size_t(bid) * 3ULL * b0_slot_stride;
    uint8_t* const pb0_cta = p1_b0    + size_t(bid) * 3ULL * b0_slot_stride;
    uint8_t* const lb1_cta = local_b1 + size_t(bid) * 3ULL * b1_slot_stride;
    uint8_t* const pb1_cta = p1_b1    + size_t(bid) * 3ULL * b1_slot_stride;

    // Prologue: push RS(0) into p1_b0[bid, slot 0]
    {
        int64_t lo8 = 0, len8 = 0;
        pipe_chunk_bounds(cta_lo8, cta_hi8, mc_u4, 0, lo8, len8);
        pipe_push_rs0_slice<BF16_HOP0>(
            pb0_cta, partial_in, in_is_f32, extra_bf16, extra_before_ar,
            peer_half_elems, lo8, len8, tid);
        pipe_signal_cta(p1_flags, f_rs, seq0, tid, hs);
    }

    int slot_c    = 0;
    int slot_next = 1;

    for (int64_t c = 0; c < num_chunks; ++c) {
        // Step 1 (TX-first, ZERO xGMI-idle phase!):
        //   slot(c-2) == slot(c+1) == slot_next (mod 3)!
        //   Waiting AG(c-2) (sent 2 iters ago -> 0-cycle fast path) simultaneously proves:
        //     (a) local_b1[slot_next] holds AG(c-2) ready to drain, AND
        //     (b) peer finished reading p1_b0[slot_next] from RS(c-2) -> 100% WAR-free!
        //   Fusing RS(c+1) + Drain(c-2) hides local HBM drain completely behind xGMI TX!
        if (c >= 2) {
            pipe_wait_cta(local_flags, f_ag, seq0 + uint64_t(c - 2), tid, hs);
        }
        if (c + 1 < num_chunks) {
            int64_t nlo8 = 0, nlen8 = 0;
            pipe_chunk_bounds(cta_lo8, cta_hi8, mc_u4, c + 1, nlo8, nlen8);
            if (c >= 2) {
                int64_t dlo8 = 0, dlen8 = 0;
                pipe_chunk_bounds(cta_lo8, cta_hi8, mc_u4, c - 2, dlo8, dlen8);
                pipe_tp2_fused_rs_and_drain<BF16_HOP0>(
                    pb0_cta + size_t(slot_next) * b0_slot_stride,
                    out_bf16_u4, partial_in, in_is_f32, extra_bf16, extra_before_ar,
                    extra_after, ex_u4_all,
                    reinterpret_cast<const uint4*>(lb1_cta + size_t(slot_next) * b1_slot_stride),
                    peer_half_elems, nlo8, nlen8, peer_half8 + dlo8, dlen8, tid);
            } else {
                pipe_push_rs0_slice<BF16_HOP0>(
                    pb0_cta + size_t(slot_next) * b0_slot_stride,
                    partial_in, in_is_f32, extra_bf16, extra_before_ar,
                    peer_half_elems, nlo8, nlen8, tid);
            }
            pipe_signal_cta(p1_flags, f_rs, seq0 + uint64_t(c + 1), tid, hs);
        } else if (c >= 2) {
            int64_t dlo8 = 0, dlen8 = 0;
            pipe_chunk_bounds(cta_lo8, cta_hi8, mc_u4, c - 2, dlo8, dlen8);
            pipe_drain_u4_to_out(
                out_bf16_u4,
                reinterpret_cast<const uint4*>(lb1_cta + size_t(slot_next) * b1_slot_stride),
                ex_u4_all, peer_half8 + dlo8, dlen8, extra_after, tid);
        }

        // Step 2: wait RS(c) (already arrived during Step 1!)
        pipe_wait_cta(local_flags, f_rs, seq0 + uint64_t(c), tid, hs);

        // Step 3: Fused Reduce + Dual-Write -> p1_b1[slot_c] (TX) AND out_bf16[my_half, c] (HBM)!
        {
            int64_t clo8 = 0, clen8 = 0;
            pipe_chunk_bounds(cta_lo8, cta_hi8, mc_u4, c, clo8, clen8);
            pipe_tp2_reduce_ag<BF16_HOP0>(
                reinterpret_cast<uint4*>(pb1_cta + size_t(slot_c) * b1_slot_stride),
                out_bf16_u4, partial_in, in_is_f32, extra_bf16, extra_before_ar,
                extra_after, ex_u4_all,
                lb0_cta + size_t(slot_c) * b0_slot_stride,
                my_half_elems, my_half8 + clo8, clo8, clen8, lt1, tid);
            pipe_signal_cta(p1_flags, f_ag, seq0 + uint64_t(c), tid, hs);
        }

        // Advance mod-3 ring slots branchlessly (0->1->2->0)
        slot_c    = slot_next;
        slot_next = (slot_next == 2) ? 0 : (slot_next + 1);
    }

    // Epilogue: drain final AG(C-2) [if C >= 2] and AG(C-1)
    if (num_chunks >= 2) {
        const int64_t k2 = num_chunks - 2;
        const size_t  s2 = size_t(k2 % 3LL);
        pipe_wait_cta(local_flags, f_ag, seq0 + uint64_t(k2), tid, hs);
        int64_t plo8 = 0, plen8 = 0;
        pipe_chunk_bounds(cta_lo8, cta_hi8, mc_u4, k2, plo8, plen8);
        pipe_drain_u4_to_out(
            out_bf16_u4,
            reinterpret_cast<const uint4*>(lb1_cta + s2 * b1_slot_stride),
            ex_u4_all, peer_half8 + plo8, plen8, extra_after, tid);
    }
    {
        const int64_t k1 = num_chunks - 1;
        const size_t  s1 = size_t(k1 % 3LL);
        pipe_wait_cta(local_flags, f_ag, seq0 + uint64_t(k1), tid, hs);
        int64_t plo8 = 0, plen8 = 0;
        pipe_chunk_bounds(cta_lo8, cta_hi8, mc_u4, k1, plo8, plen8);
        pipe_drain_u4_to_out(
            out_bf16_u4,
            reinterpret_cast<const uint4*>(lb1_cta + s1 * b1_slot_stride),
            ex_u4_all, peer_half8 + plo8, plen8, extra_after, tid);
    }

    const uint64_t seq_final = seq0 + uint64_t(num_chunks - 1);
    xgmi_pf_exit_barrier<2>(
        local_flags, p1_flags, local_flags, local_flags,
        seq_counter_dev, seq_final, static_cast<uint32_t>(nctas), hs);
}

// ============================================================================
// 2. TP=4 Hypercube / FullMesh / PCIe Pipelined RS+AG (S=4, <=48 CTAs)
// ============================================================================
template <bool BF16_HOP0>
__global__ __launch_bounds__(256)
void xgmi_ar_rsag_pipe_tp4_kernel(
    uint8_t* __restrict__ local_b0, uint8_t* __restrict__ local_b1, uint8_t* __restrict__ local_b2,
    uint8_t* __restrict__ p1_b0,    uint8_t* __restrict__ p2_b1,
    uint8_t* __restrict__ p2_b2,    uint8_t* __restrict__ p1_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags, uint64_t* __restrict__ p2_flags,
    uint64_t* __restrict__ seq_counter_dev,
    uint32_t lt_mask, int32_t cube_coord,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    uint4* __restrict__ out_bf16_u4,
    int64_t Q8, int64_t mc_q8, int64_t num_chunks,
    size_t b0_q_stride, size_t b1_slot_stride, size_t q_bf16_stride
) {
    __shared__ uint64_t s_seq0;
    const int tid   = int(threadIdx.x);
    const int bid   = int(blockIdx.x);
    const int nctas = int(gridDim.x);
    const bool hs   = (lt_mask & kLtHostStaged) != 0u;
    const bool lt1  = (lt_mask & 1u) != 0u;
    const bool lt2  = (lt_mask & 2u) != 0u;
    const int  c0   = cube_coord & 1;
    const int  c1   = (cube_coord >> 1) & 1;

    if (tid == 0) {
        s_seq0 = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    }
    __syncthreads();
    const uint64_t seq0 = s_seq0;

    xgmi_pf_entry_barrier<4>(local_flags, p1_flags, p2_flags, local_flags, seq0, static_cast<uint32_t>(nctas), hs);

    const bool extra_after = (!extra_before_ar && extra_bf16 != nullptr);
    const uint4* ex_u4_all = reinterpret_cast<const uint4*>(extra_bf16);

    const int64_t Q_elems = Q8 << 3;
    const int64_t cta_lo8 = (int64_t(bid) * Q8) / nctas;
    const int64_t cta_hi8 = (int64_t(bid + 1) * Q8) / nctas;

    const int f_rs0 = pipe_tp4_flag_slot(0, bid);
    const int f_rs1 = pipe_tp4_flag_slot(1, bid);
    const int f_ag1 = pipe_tp4_flag_slot(2, bid);
    const int f_ag0 = pipe_tp4_flag_slot(3, bid);

    const size_t b0_slot_stride = 2ULL * b0_q_stride;
    const size_t b2_slot_stride = 3ULL * q_bf16_stride;

    uint8_t* const lb0_cta = local_b0 + size_t(bid) * 4ULL * b0_slot_stride;
    uint8_t* const pb0_cta = p1_b0    + size_t(bid) * 4ULL * b0_slot_stride;
    uint8_t* const lb1_cta = local_b1 + size_t(bid) * 4ULL * b1_slot_stride;
    uint8_t* const pb1_cta = p2_b1    + size_t(bid) * 4ULL * b1_slot_stride;
    uint8_t* const lb2_cta = local_b2 + size_t(bid) * 4ULL * b2_slot_stride;
    uint8_t* const p2b2_cta = p2_b2   + size_t(bid) * 4ULL * b2_slot_stride;
    uint8_t* const p1b2_cta = p1_b2   + size_t(bid) * 4ULL * b2_slot_stride;

    const int64_t other_q0_off = int64_t((1 - c0) * 2 + 0) * Q_elems;
    const int64_t other_q1_off = int64_t((1 - c0) * 2 + 1) * Q_elems;
    const int64_t other_q0_8   = int64_t((1 - c0) * 2 + 0) * Q8;
    const int64_t other_q1_8   = int64_t((1 - c0) * 2 + 1) * Q8;
    const int64_t p2_q_off     = int64_t(c0 * 2 + (1 - c1)) * Q_elems;
    const int64_t p2_q_8       = int64_t(c0 * 2 + (1 - c1)) * Q8;
    const int64_t my_q_off     = int64_t(c0 * 2 + c1) * Q_elems;
    const int64_t my_q_8       = int64_t(c0 * 2 + c1) * Q8;

    auto push_rs0 = [&](int64_t k) {
        const size_t s = size_t(k & 3LL);
        int64_t lo8 = 0, len8 = 0;
        pipe_chunk_bounds(cta_lo8, cta_hi8, mc_q8, k, lo8, len8);
        uint8_t* dst = pb0_cta + s * b0_slot_stride;
        pipe_push_rs0_slice<BF16_HOP0>(
            dst, partial_in, in_is_f32, extra_bf16, extra_before_ar, other_q0_off, lo8, len8, tid);
        pipe_push_rs0_slice<BF16_HOP0>(
            dst + b0_q_stride, partial_in, in_is_f32, extra_bf16, extra_before_ar, other_q1_off, lo8, len8, tid);
        pipe_signal_cta(p1_flags, f_rs0, seq0 + uint64_t(k), tid, hs);
    };

    auto finish_ag0 = [&](int64_t k) {
        pipe_wait_cta(local_flags, f_ag1, seq0 + uint64_t(k), tid, hs);
        const size_t s = size_t(k & 3LL);
        int64_t lo8 = 0, len8 = 0;
        pipe_chunk_bounds(cta_lo8, cta_hi8, mc_q8, k, lo8, len8);
        const uint4* src_ag1 = reinterpret_cast<const uint4*>(lb2_cta + s * b2_slot_stride);
        uint4* dst_ag0_sub = reinterpret_cast<uint4*>(
            p1b2_cta + s * b2_slot_stride + size_t(1 + (1 - c1)) * q_bf16_stride);
        pipe_forward_1_to_1(dst_ag0_sub, out_bf16_u4, src_ag1, ex_u4_all, p2_q_8 + lo8, len8, extra_after, tid);
        pipe_signal_cta(p1_flags, f_ag0, seq0 + uint64_t(k), tid, hs);
    };

    auto drain_ag0 = [&](int64_t k) {
        pipe_wait_cta(local_flags, f_ag0, seq0 + uint64_t(k), tid, hs);
        const size_t s = size_t(k & 3LL);
        int64_t lo8 = 0, len8 = 0;
        pipe_chunk_bounds(cta_lo8, cta_hi8, mc_q8, k, lo8, len8);
        const uint8_t* base = lb2_cta + s * b2_slot_stride + q_bf16_stride;
        pipe_drain_u4_to_out(
            out_bf16_u4, reinterpret_cast<const uint4*>(base),
            ex_u4_all, other_q0_8 + lo8, len8, extra_after, tid);
        pipe_drain_u4_to_out(
            out_bf16_u4, reinterpret_cast<const uint4*>(base + q_bf16_stride),
            ex_u4_all, other_q1_8 + lo8, len8, extra_after, tid);
    };

    // Prologue: push RS0(0)
    push_rs0(0);

    for (int64_t c = 0; c < num_chunks; ++c) {
        const size_t sc = size_t(c & 3LL);
        int64_t clo8 = 0, clen8 = 0;
        pipe_chunk_bounds(cta_lo8, cta_hi8, mc_q8, c, clo8, clen8);

        // Step 1 (TX-first): push RS0(c+1) to p1
        if (c + 1 < num_chunks) push_rs0(c + 1);

        // Step 2: wait RS0(c) -> reduce Quarter(c0, 1-c1) -> push RS1(c) to p2
        pipe_wait_cta(local_flags, f_rs0, seq0 + uint64_t(c), tid, hs);
        pipe_rs1_reduce_push<BF16_HOP0>(
            reinterpret_cast<float*>(pb1_cta + sc * b1_slot_stride),
            partial_in, in_is_f32, extra_bf16, extra_before_ar,
            lb0_cta + sc * b0_slot_stride + size_t(1 - c1) * b0_q_stride,
            p2_q_off, clo8, clen8, lt1, tid);
        pipe_signal_cta(p2_flags, f_rs1, seq0 + uint64_t(c), tid, hs);

        // Step 3: wait AG1(c-1) -> forward second half of AG0(c-1) to p1 + out[p2_q] (hides RS1(c) RTT!)
        if (c >= 1) finish_ag0(c - 1);

        // Step 4: wait RS1(c) -> Reduce + Dual-Push AG1(c) to p2 & half AG0(c) to p1 + out[my_q]
        pipe_wait_cta(local_flags, f_rs1, seq0 + uint64_t(c), tid, hs);
        pipe_tp4_reduce_dual_ag<BF16_HOP0>(
            reinterpret_cast<uint4*>(p2b2_cta + sc * b2_slot_stride),
            reinterpret_cast<uint4*>(p1b2_cta + sc * b2_slot_stride + size_t(1 + c1) * q_bf16_stride),
            out_bf16_u4, partial_in, in_is_f32, extra_bf16, extra_before_ar,
            extra_after, ex_u4_all,
            lb0_cta + sc * b0_slot_stride + size_t(c1) * b0_q_stride,
            reinterpret_cast<const float*>(lb1_cta + sc * b1_slot_stride),
            my_q_off, my_q_8 + clo8, clo8, clen8, lt1, lt2, tid);
        pipe_signal_cta(p2_flags, f_ag1, seq0 + uint64_t(c), tid, hs);

        // Step 5: drain AG0(c-2) -> out[other_h]
        if (c >= 2) drain_ag0(c - 2);
    }

    // Epilogue: complete AG0(C-1) and drain AG0(C-2), AG0(C-1)
    finish_ag0(num_chunks - 1);
    if (num_chunks >= 2) drain_ag0(num_chunks - 2);
    drain_ag0(num_chunks - 1);

    const uint64_t seq_final = seq0 + uint64_t(num_chunks - 1);
    xgmi_pf_exit_barrier<4>(
        local_flags, p1_flags, p2_flags, local_flags,
        seq_counter_dev, seq_final, static_cast<uint32_t>(nctas), hs);
}

// ============================================================================
// 3. TP=4 Asymmetric Direct-Link Tree4 Pipelined RS+AG (100% 1-hop, S=4, <=64 CTAs)
// ============================================================================
template <bool IS_HUB, bool BF16_HOP0>
__global__ __launch_bounds__(256)
void xgmi_ar_rsag_pipe_tree4_kernel(
    uint8_t* __restrict__ local_b0, uint8_t* __restrict__ local_b1, uint8_t* __restrict__ local_b2,
    uint8_t* __restrict__ p1_b0,    uint8_t* __restrict__ p2_b1,
    uint8_t* __restrict__ p2_b2,    uint8_t* __restrict__ p1_b2,
    uint64_t* __restrict__ local_flags, uint64_t* __restrict__ p1_flags, uint64_t* __restrict__ p2_flags,
    uint64_t* __restrict__ seq_counter_dev,
    uint32_t lt_mask,
    const void* __restrict__ partial_in, int32_t in_is_f32,
    const uint16_t* __restrict__ extra_bf16, int32_t extra_before_ar,
    uint4* __restrict__ out_bf16_u4,
    int64_t half8, int64_t mc_h8, int64_t num_chunks,
    size_t b0_h_stride, size_t b1_slot_stride, size_t h_bf16_stride
) {
    __shared__ uint64_t s_seq0;
    const int tid   = int(threadIdx.x);
    const int bid   = int(blockIdx.x);
    const int nctas = int(gridDim.x);

    if (tid == 0) {
        s_seq0 = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    }
    __syncthreads();
    const uint64_t seq0 = s_seq0;

    xgmi_pf_tree4_entry_barrier<IS_HUB>(local_flags, p1_flags, p2_flags, seq0, static_cast<uint32_t>(nctas));

    const bool extra_after = (!extra_before_ar && extra_bf16 != nullptr);
    const uint4* ex_u4_all = reinterpret_cast<const uint4*>(extra_bf16);

    const int64_t half_elems = half8 << 3;
    const int64_t cta_lo8    = (int64_t(bid) * half8) / nctas;
    const int64_t cta_hi8    = (int64_t(bid + 1) * half8) / nctas;

    const int pbid  = cta_flag_slot(bid);
    const int f_rs0 = kU64Data0 + pbid;
    const int f_ag0 = kU64Data2 + pbid; // Leaf receives AG0 from Hub (disjoint rank!)

    const size_t b0_slot_stride = 2ULL * b0_h_stride;
    const size_t b2_slot_stride = 2ULL * h_bf16_stride;

    if constexpr (!IS_HUB) {
        (void)local_b0;
        (void)local_b1;
        (void)p2_b1;
        (void)p2_b2;
        (void)p1_b2;
        (void)lt_mask;
        (void)b1_slot_stride;
        uint8_t* const pb0_cta = p1_b0    + size_t(bid) * 4ULL * b0_slot_stride;
        uint8_t* const lb2_cta = local_b2 + size_t(bid) * 4ULL * b2_slot_stride;

        auto leaf_push_rs0 = [&](int64_t k) {
            const size_t s = size_t(k & 3LL);
            int64_t lo8 = 0, len8 = 0;
            pipe_chunk_bounds(cta_lo8, cta_hi8, mc_h8, k, lo8, len8);
            uint8_t* dst = pb0_cta + s * b0_slot_stride;
            pipe_push_rs0_slice<BF16_HOP0>(
                dst, partial_in, in_is_f32, extra_bf16, extra_before_ar, 0LL, lo8, len8, tid);
            pipe_push_rs0_slice<BF16_HOP0>(
                dst + b0_h_stride, partial_in, in_is_f32, extra_bf16, extra_before_ar, half_elems, lo8, len8, tid);
            pipe_signal_cta(p1_flags, f_rs0, seq0 + uint64_t(k), tid, false);
        };

        // Leaf Prologue: push 2 chunks ahead (keeps intra-OAM TX saturated & guarantees acyclic Hub flow!)
        leaf_push_rs0(0);
        if (num_chunks >= 2) leaf_push_rs0(1);

        for (int64_t c = 0; c < num_chunks; ++c) {
            if (c + 2 < num_chunks) leaf_push_rs0(c + 2);
            pipe_wait_cta(local_flags, f_ag0, seq0 + uint64_t(c), tid, false);
            const size_t sc = size_t(c & 3LL);
            int64_t lo8 = 0, len8 = 0;
            pipe_chunk_bounds(cta_lo8, cta_hi8, mc_h8, c, lo8, len8);
            const uint8_t* base = lb2_cta + sc * b2_slot_stride;
            pipe_drain_u4_to_out(
                out_bf16_u4, reinterpret_cast<const uint4*>(base),
                ex_u4_all, lo8, len8, extra_after, tid);
            pipe_drain_u4_to_out(
                out_bf16_u4, reinterpret_cast<const uint4*>(base + h_bf16_stride),
                ex_u4_all, half8 + lo8, len8, extra_after, tid);
        }
    } else {
        (void)p1_b0;
        const bool lt1  = (lt_mask & 1u) != 0u;
        const bool lt2  = (lt_mask & 2u) != 0u;
        const int f_rs1 = kU64Data1 + pbid;
        const int f_ag1 = kU64Data2 + pbid; // Hub receives AG1 from Peer Hub
        uint8_t* const lb0_cta  = local_b0 + size_t(bid) * 4ULL * b0_slot_stride;
        uint8_t* const lb1_cta  = local_b1 + size_t(bid) * 4ULL * b1_slot_stride;
        uint8_t* const pb1_cta  = p2_b1    + size_t(bid) * 4ULL * b1_slot_stride;
        uint8_t* const lb2_cta  = local_b2 + size_t(bid) * 4ULL * b2_slot_stride;
        uint8_t* const p2b2_cta = p2_b2    + size_t(bid) * 4ULL * b2_slot_stride;
        uint8_t* const p1b2_cta = p1_b2    + size_t(bid) * 4ULL * b2_slot_stride;

        const size_t  my_h_sub        = lt2 ? 0ULL : 1ULL;
        const size_t  peer_h_sub      = lt2 ? 1ULL : 0ULL;
        const int64_t my_half_elems   = lt2 ? 0LL : half_elems;
        const int64_t peer_half_elems = lt2 ? half_elems : 0LL;
        const int64_t my_half8        = lt2 ? 0LL : half8;
        const int64_t peer_half8      = lt2 ? half8 : 0LL;

        auto hub_forward_ag0 = [&](int64_t k) {
            pipe_wait_cta(local_flags, f_ag1, seq0 + uint64_t(k), tid, false);
            const size_t s = size_t(k & 3LL);
            int64_t lo8 = 0, len8 = 0;
            pipe_chunk_bounds(cta_lo8, cta_hi8, mc_h8, k, lo8, len8);
            const uint4* src_u4 = reinterpret_cast<const uint4*>(lb2_cta + s * b2_slot_stride);
            uint4* dst_leaf_u4  = reinterpret_cast<uint4*>(p1b2_cta + s * b2_slot_stride + peer_h_sub * h_bf16_stride);
            pipe_forward_1_to_1(dst_leaf_u4, out_bf16_u4, src_u4, ex_u4_all, peer_half8 + lo8, len8, extra_after, tid);
            pipe_signal_cta(p1_flags, f_ag0, seq0 + uint64_t(k), tid, false);
        };

        for (int64_t c = 0; c < num_chunks; ++c) {
            const size_t sc = size_t(c & 3LL);
            int64_t clo8 = 0, clen8 = 0;
            pipe_chunk_bounds(cta_lo8, cta_hi8, mc_h8, c, clo8, clen8);

            // Step 1: wait RS0(c) from Leaf -> reduce peer half -> push RS1(c) over 1-hop P2
            pipe_wait_cta(local_flags, f_rs0, seq0 + uint64_t(c), tid, false);
            pipe_rs1_reduce_push<BF16_HOP0>(
                reinterpret_cast<float*>(pb1_cta + sc * b1_slot_stride),
                partial_in, in_is_f32, extra_bf16, extra_before_ar,
                lb0_cta + sc * b0_slot_stride + peer_h_sub * b0_h_stride,
                peer_half_elems, clo8, clen8, lt1, tid);
            pipe_signal_cta(p2_flags, f_rs1, seq0 + uint64_t(c), tid, false);

            // Step 2: forward AG1(c-1) -> Leaf + own out_bf16 (hides inter-OAM RS1(c) RTT!)
            if (c >= 1) hub_forward_ag0(c - 1);

            // Step 3: wait RS1(c) from Peer Hub -> Reduce + Dual-Push AG1(c) to Peer Hub & half AG0(c) to Leaf
            pipe_wait_cta(local_flags, f_rs1, seq0 + uint64_t(c), tid, false);
            pipe_tp4_reduce_dual_ag<BF16_HOP0>(
                reinterpret_cast<uint4*>(p2b2_cta + sc * b2_slot_stride),
                reinterpret_cast<uint4*>(p1b2_cta + sc * b2_slot_stride + my_h_sub * h_bf16_stride),
                out_bf16_u4, partial_in, in_is_f32, extra_bf16, extra_before_ar,
                extra_after, ex_u4_all,
                lb0_cta + sc * b0_slot_stride + my_h_sub * b0_h_stride,
                reinterpret_cast<const float*>(lb1_cta + sc * b1_slot_stride),
                my_half_elems, my_half8 + clo8, clo8, clen8, lt1, lt2, tid);
            pipe_signal_cta(p2_flags, f_ag1, seq0 + uint64_t(c), tid, false);
        }

        // Hub Epilogue: forward final AG1(C-1) -> Leaf + own out_bf16
        hub_forward_ag0(num_chunks - 1);
    }

    const uint64_t seq_final = seq0 + uint64_t(num_chunks - 1);
    xgmi_pf_tree4_exit_barrier<IS_HUB>(
        local_flags, p1_flags, p2_flags, seq_counter_dev, seq_final, static_cast<uint32_t>(nctas));
}

// ============================================================================
// 4. TP=8 Hypercube / Twisted-Cube / FullMesh / PCIe Pipelined RS+AG (S=4, <=32 CTAs)
// ============================================================================
template <bool BF16_HOP0>
__global__ __launch_bounds__(256)
void xgmi_ar_rsag_pipe_tp8_kernel(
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
    int64_t E8, int64_t mc_e8, int64_t num_chunks,
    size_t b0_e_stride, size_t e_f32_stride, size_t e_bf16_stride
) {
    __shared__ uint64_t s_seq0;
    const int tid   = int(threadIdx.x);
    const int bid   = int(blockIdx.x);
    const int nctas = int(gridDim.x);
    const bool hs   = (lt_mask & kLtHostStaged) != 0u;
    const bool lt1  = (lt_mask & 1u) != 0u;
    const bool lt2  = (lt_mask & 2u) != 0u;
    const bool lt3  = (lt_mask & 4u) != 0u;
    const int  c0   = cube_coord & 1;
    const int  c1   = (cube_coord >> 1) & 1;
    const int  c2   = (cube_coord >> 2) & 1;

    if (tid == 0) {
        s_seq0 = __hip_atomic_load(&local_flags[kU64GlobalSeq], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
    }
    __syncthreads();
    const uint64_t seq0 = s_seq0;

    xgmi_pf_entry_barrier<8>(local_flags, p1_flags, p2_flags, p3_flags, seq0, static_cast<uint32_t>(nctas), hs);

    const bool extra_after = (!extra_before_ar && extra_bf16 != nullptr);
    const uint4* ex_u4_all = reinterpret_cast<const uint4*>(extra_bf16);

    const int64_t E_elems = E8 << 3;
    const int64_t cta_lo8 = (int64_t(bid) * E8) / nctas;
    const int64_t cta_hi8 = (int64_t(bid + 1) * E8) / nctas;

    const int f_rs0 = pipe_tp8_flag_slot(0, bid);
    const int f_rs1 = pipe_tp8_flag_slot(1, bid);
    const int f_rs2 = pipe_tp8_flag_slot(2, bid);
    const int f_ag2 = pipe_tp8_flag_slot(3, bid);
    const int f_ag1 = pipe_tp8_flag_slot(4, bid);
    const int f_ag0 = pipe_tp8_flag_slot(5, bid);

    const size_t b0_slot_stride = 4ULL * b0_e_stride;
    const size_t b1_ag1_off     = 2ULL * e_f32_stride;
    const size_t b1_slot_stride = b1_ag1_off + 2ULL * e_bf16_stride;
    const size_t b2_ag2_off     = e_f32_stride;
    const size_t b2_ag0_off     = e_f32_stride + e_bf16_stride;
    const size_t b2_slot_stride = b2_ag0_off + 4ULL * e_bf16_stride;

    uint8_t* const lb0_cta  = local_b0 + size_t(bid) * 4ULL * b0_slot_stride;
    uint8_t* const pb0_cta  = p1_b0    + size_t(bid) * 4ULL * b0_slot_stride;
    uint8_t* const lb1_cta  = local_b1 + size_t(bid) * 4ULL * b1_slot_stride;
    uint8_t* const pb1_cta  = p2_b1    + size_t(bid) * 4ULL * b1_slot_stride;
    uint8_t* const lb2_cta  = local_b2 + size_t(bid) * 4ULL * b2_slot_stride;
    uint8_t* const p3b2_cta = p3_b2    + size_t(bid) * 4ULL * b2_slot_stride;
    uint8_t* const p1b2_cta = p1_b2    + size_t(bid) * 4ULL * b2_slot_stride;

    const int64_t other_h_e0 = int64_t((1 - c0) * 4) * E_elems;
    const int64_t other_h_8  = int64_t((1 - c0) * 4) * E8;
    const int64_t p2_q_e0    = int64_t(c0 * 4 + (1 - c1) * 2) * E_elems;
    const int64_t p2_q_8     = int64_t(c0 * 4 + (1 - c1) * 2) * E8;
    const int64_t p3_e_off   = int64_t(c0 * 4 + c1 * 2 + (1 - c2)) * E_elems;
    const int64_t p3_e_8     = int64_t(c0 * 4 + c1 * 2 + (1 - c2)) * E8;
    const int64_t my_e_off   = int64_t(c0 * 4 + c1 * 2 + c2) * E_elems;
    const int64_t my_e_8     = int64_t(c0 * 4 + c1 * 2 + c2) * E8;

    auto push_rs0 = [&](int64_t k) {
        const size_t s = size_t(k & 3LL);
        int64_t lo8 = 0, len8 = 0;
        pipe_chunk_bounds(cta_lo8, cta_hi8, mc_e8, k, lo8, len8);
        uint8_t* dst = pb0_cta + s * b0_slot_stride;
        #pragma unroll
        for (int sub4 = 0; sub4 < 4; ++sub4) {
            pipe_push_rs0_slice<BF16_HOP0>(
                dst + size_t(sub4) * b0_e_stride,
                partial_in, in_is_f32, extra_bf16, extra_before_ar,
                other_h_e0 + int64_t(sub4) * E_elems, lo8, len8, tid);
        }
        pipe_signal_cta(p1_flags, f_rs0, seq0 + uint64_t(k), tid, hs);
    };

    auto finish_ag1 = [&](int64_t k) {
        pipe_wait_cta(local_flags, f_ag2, seq0 + uint64_t(k), tid, hs);
        const size_t s = size_t(k & 3LL);
        int64_t lo8 = 0, len8 = 0;
        pipe_chunk_bounds(cta_lo8, cta_hi8, mc_e8, k, lo8, len8);
        const uint4* src_ag2 = reinterpret_cast<const uint4*>(lb2_cta + s * b2_slot_stride + b2_ag2_off);
        uint4* dst_p2_ag1 = reinterpret_cast<uint4*>(
            pb1_cta + s * b1_slot_stride + b1_ag1_off + size_t(1 - c2) * e_bf16_stride);
        uint4* dst_p1_ag0 = reinterpret_cast<uint4*>(
            p1b2_cta + s * b2_slot_stride + b2_ag0_off + size_t(c1 * 2 + (1 - c2)) * e_bf16_stride);
        pipe_forward_1_to_2(
            dst_p2_ag1, dst_p1_ag0, out_bf16_u4, src_ag2, ex_u4_all, p3_e_8 + lo8, len8, extra_after, tid);
        pipe_signal_cta(p2_flags, f_ag1, seq0 + uint64_t(k), tid, hs);
    };

    auto finish_ag0 = [&](int64_t k) {
        pipe_wait_cta(local_flags, f_ag1, seq0 + uint64_t(k), tid, hs);
        const size_t s = size_t(k & 3LL);
        int64_t lo8 = 0, len8 = 0;
        pipe_chunk_bounds(cta_lo8, cta_hi8, mc_e8, k, lo8, len8);
        const uint8_t* src_base = lb1_cta + s * b1_slot_stride + b1_ag1_off;
        uint8_t* dst_base = p1b2_cta + s * b2_slot_stride + b2_ag0_off + size_t((1 - c1) * 2) * e_bf16_stride;
        #pragma unroll
        for (int a2 = 0; a2 < 2; ++a2) {
            pipe_forward_1_to_1(
                reinterpret_cast<uint4*>(dst_base + size_t(a2) * e_bf16_stride),
                out_bf16_u4,
                reinterpret_cast<const uint4*>(src_base + size_t(a2) * e_bf16_stride),
                ex_u4_all, p2_q_8 + int64_t(a2) * E8 + lo8, len8, extra_after, tid);
        }
        pipe_signal_cta(p1_flags, f_ag0, seq0 + uint64_t(k), tid, hs);
    };

    auto drain_ag0 = [&](int64_t k) {
        pipe_wait_cta(local_flags, f_ag0, seq0 + uint64_t(k), tid, hs);
        const size_t s = size_t(k & 3LL);
        int64_t lo8 = 0, len8 = 0;
        pipe_chunk_bounds(cta_lo8, cta_hi8, mc_e8, k, lo8, len8);
        const uint8_t* src_base = lb2_cta + s * b2_slot_stride + b2_ag0_off;
        #pragma unroll
        for (int sub4 = 0; sub4 < 4; ++sub4) {
            pipe_drain_u4_to_out(
                out_bf16_u4,
                reinterpret_cast<const uint4*>(src_base + size_t(sub4) * e_bf16_stride),
                ex_u4_all, other_h_8 + int64_t(sub4) * E8 + lo8, len8, extra_after, tid);
        }
    };

    // Prologue: push RS0(0)
    push_rs0(0);

    for (int64_t c = 0; c < num_chunks; ++c) {
        const size_t sc = size_t(c & 3LL);
        int64_t clo8 = 0, clen8 = 0;
        pipe_chunk_bounds(cta_lo8, cta_hi8, mc_e8, c, clo8, clen8);

        // Step 1 (TX-first): push RS0(c+1) to p1
        if (c + 1 < num_chunks) push_rs0(c + 1);

        // Step 2: wait RS0(c) -> reduce Quad(c0, 1-c1) -> push RS1(c) to p2
        pipe_wait_cta(local_flags, f_rs0, seq0 + uint64_t(c), tid, hs);
        #pragma unroll
        for (int a2 = 0; a2 < 2; ++a2) {
            pipe_rs1_reduce_push<BF16_HOP0>(
                reinterpret_cast<float*>(pb1_cta + sc * b1_slot_stride + size_t(a2) * e_f32_stride),
                partial_in, in_is_f32, extra_bf16, extra_before_ar,
                lb0_cta + sc * b0_slot_stride + size_t((1 - c1) * 2 + a2) * b0_e_stride,
                p2_q_e0 + int64_t(a2) * E_elems, clo8, clen8, lt1, tid);
        }
        pipe_signal_cta(p2_flags, f_rs1, seq0 + uint64_t(c), tid, hs);

        // Step 3: wait AG2(c-1) -> forward AG1(c-1) to p2 & p1 + out[p3_e] (hides RS1(c) RTT!)
        if (c >= 1) finish_ag1(c - 1);

        // Step 4: wait RS1(c) -> reduce Eighth(c0, c1, 1-c2) -> push RS2(c) to p3
        pipe_wait_cta(local_flags, f_rs1, seq0 + uint64_t(c), tid, hs);
        pipe_tp8_rs2_reduce_push<BF16_HOP0>(
            reinterpret_cast<float*>(p3b2_cta + sc * b2_slot_stride),
            partial_in, in_is_f32, extra_bf16, extra_before_ar,
            lb0_cta + sc * b0_slot_stride + size_t(c1 * 2 + (1 - c2)) * b0_e_stride,
            reinterpret_cast<const float*>(lb1_cta + sc * b1_slot_stride + size_t(1 - c2) * e_f32_stride),
            p3_e_off, clo8, clen8, lt1, lt2, tid);
        pipe_signal_cta(p3_flags, f_rs2, seq0 + uint64_t(c), tid, hs);

        // Step 5: wait AG1(c-1) -> forward AG0(c-1) to p1 + out[p2_q] (hides RS2(c) RTT!)
        if (c >= 1) finish_ag0(c - 1);

        // Step 6: wait RS2(c) -> Reduce owned Eighth(c0, c1, c2) + Triple-Link Push -> p3, p2, p1 + out[my_e]
        pipe_wait_cta(local_flags, f_rs2, seq0 + uint64_t(c), tid, hs);
        pipe_tp8_reduce_triple_ag<BF16_HOP0>(
            reinterpret_cast<uint4*>(p3b2_cta + sc * b2_slot_stride + b2_ag2_off),
            reinterpret_cast<uint4*>(pb1_cta + sc * b1_slot_stride + b1_ag1_off + size_t(c2) * e_bf16_stride),
            reinterpret_cast<uint4*>(p1b2_cta + sc * b2_slot_stride + b2_ag0_off + size_t(c1 * 2 + c2) * e_bf16_stride),
            out_bf16_u4, partial_in, in_is_f32, extra_bf16, extra_before_ar,
            extra_after, ex_u4_all,
            lb0_cta + sc * b0_slot_stride + size_t(c1 * 2 + c2) * b0_e_stride,
            reinterpret_cast<const float*>(lb1_cta + sc * b1_slot_stride + size_t(c2) * e_f32_stride),
            reinterpret_cast<const float*>(lb2_cta + sc * b2_slot_stride),
            my_e_off, my_e_8 + clo8, clo8, clen8, lt1, lt2, lt3, tid);
        pipe_signal_cta(p3_flags, f_ag2, seq0 + uint64_t(c), tid, hs);

        // Step 7: drain AG0(c-2) -> out[other_h]
        if (c >= 2) drain_ag0(c - 2);
    }

    // Epilogue: complete AG1(C-1), AG0(C-1), and drain AG0(C-2), AG0(C-1)
    finish_ag1(num_chunks - 1);
    finish_ag0(num_chunks - 1);
    if (num_chunks >= 2) drain_ag0(num_chunks - 2);
    drain_ag0(num_chunks - 1);

    const uint64_t seq_final = seq0 + uint64_t(num_chunks - 1);
    xgmi_pf_exit_barrier<8>(
        local_flags, p1_flags, p2_flags, p3_flags,
        seq_counter_dev, seq_final, static_cast<uint32_t>(nctas), hs);
}

// ============================================================================
// Host Dispatcher: `try_launch_xgmi_ar_rsag_pipelined(...)`
// Returns true if launched (setting `out_vec_done` to the vectorized prefix;
// any remaining <16/32/64 tail falls through cleanly to step 3 in xgmi_p2p.hip),
// or false to fall back cleanly to the existing non-pipelined RS+AG kernels!
// ============================================================================
static inline int64_t pipe_choose_mc_u4(
    int64_t max_cta_u4, int64_t max_fit_u4, int64_t target_chunks,
    int64_t min_pref_u4, int64_t max_pref_u4
) noexcept {
    if (max_fit_u4 < 16LL || max_cta_u4 < 32LL) return 0LL;
    int64_t mc = max_cta_u4 / target_chunks;
    if (mc < min_pref_u4) mc = min_pref_u4;
    if (mc > max_pref_u4) mc = max_pref_u4;
    if (mc > max_fit_u4)  mc = max_fit_u4;

    // Align to 1024 (exact 4x-unrolled 256-thr burst), 512 (2x), 256 (1x), or 64 (1 Wave64)
    auto align_mc = [](int64_t v) noexcept -> int64_t {
        if (v >= 1024LL) return v & ~1023LL;
        if (v >= 512LL)  return v & ~511LL;
        if (v >= 256LL)  return v & ~255LL;
        if (v >= 64LL)   return v & ~63LL;
        return v & ~15LL;
    };
    mc = align_mc(mc);

    // Ensure at least 2 micro-chunks fit across the CTA slice
    if (mc > 0LL && (max_cta_u4 + mc - 1LL) / mc < 2LL) {
        mc = align_mc(max_cta_u4 / 2LL);
    }
    if (mc > max_fit_u4) mc = max_fit_u4 & ~15LL;
    return mc;
}

static inline bool try_launch_xgmi_ar_rsag_pipelined(
    const SybilaXgmiPeers* peers,
    const ResolvedXgmiTopo& topo,
    uint32_t lt,
    const void* partial_in, int32_t in_is_f32,
    const void* extra_bf16, int32_t extra_before_ar,
    void* out_bf16,
    int64_t total_elems,
    size_t half_bytes,
    bool bf16_h0_base,
    int64_t& out_vec_done,
    uint64_t* seq_counter_dev,
    hipStream_t stream
) {
    if (host_pipe_disabled() || peers == nullptr) return false;

    const int64_t payload_bytes = total_elems * 2LL;
    if (payload_bytes < 262144LL || half_bytes < 65536ULL) return false;

    const bool aligned_io =
        ((reinterpret_cast<uintptr_t>(partial_in) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_bf16)   & 15u) == 0u) &&
        (extra_bf16 == nullptr || (reinterpret_cast<uintptr_t>(extra_bf16) & 15u) == 0u);
    if (!aligned_io) return false;

    const int32_t tp = peers->tp_size;
    const int32_t r  = peers->rank;
    const int32_t p1 = peers->peer1;
    const int32_t p2 = (tp >= 4) ? peers->peer2 : r;
    const int32_t p3 = (tp >= 8) ? peers->peer3 : r;
    uint64_t* const lfl  = peers->flags[r];
    uint64_t* const p1fl = peers->flags[p1];
    uint64_t* const p2fl = peers->flags[p2];
    uint64_t* const p3fl = peers->flags[p3];

    const size_t cap_bytes = half_bytes * 2ULL;

    // ------------------------------------------------------------------------
    // Case A: TP=4 Asymmetric Direct-Link Tree4 (100% 1-hop, S=4, <=64 CTAs)
    // ------------------------------------------------------------------------
    if (tp == 4 && topo.use_tree4 && !topo.is_host_staged && total_elems >= 32) {
        const int64_t vec_total = total_elems & ~15LL;
        const int64_t half8     = vec_total >> 4;
        unsigned desired = (payload_bytes >= 8388608LL && cap_bytes >= 12ULL * 1024ULL * 1024ULL) ? 64u
                         : ((payload_bytes >= 524288LL) ? 32u : 16u);
        unsigned grid = host_select_pf_grid(topo, 4, desired);
        if (grid > 64u) grid = 64u;
        if (grid == 0u) return false;

        const size_t slot_budget = (cap_bytes / (size_t(grid) * 4ULL)) & ~size_t(255ULL);
        // Worst slot stride: BF16_HOP0 -> max(2*h_bf16, h_f32) <= 2*h_bf16; !BF16_HOP0 -> 2*h_f32
        const size_t unit_budget = (slot_budget / 2ULL) & ~size_t(255ULL);
        const int64_t max_fit_u4 = bf16_h0_base ? int64_t(unit_budget / 16ULL) : int64_t(unit_budget / 32ULL);
        const int64_t max_cta_u4 = (half8 + int64_t(grid) - 1LL) / int64_t(grid);
        const int64_t mc_h8      = pipe_choose_mc_u4(max_cta_u4, max_fit_u4, 10LL, 256LL, 2048LL);
        if (mc_h8 < 16LL) return false;

        const int64_t num_chunks     = (max_cta_u4 + mc_h8 - 1LL) / mc_h8;
        const size_t  h_bf16_stride  = pipe_align_up_256(size_t(mc_h8) * 16ULL);
        const size_t  h_f32_stride   = pipe_align_up_256(size_t(mc_h8) * 32ULL);
        const size_t  b0_h_stride    = bf16_h0_base ? h_bf16_stride : h_f32_stride;
        const size_t  b0_slot_stride = 2ULL * b0_h_stride;
        const size_t  b1_slot_stride = h_f32_stride;
        const size_t  b2_slot_stride = 2ULL * h_bf16_stride;

        if (num_chunks < 2LL ||
            size_t(grid) * 4ULL * b0_slot_stride > cap_bytes ||
            size_t(grid) * 4ULL * b1_slot_stride > cap_bytes ||
            size_t(grid) * 4ULL * b2_slot_stride > cap_bytes) {
            return false;
        }

        uint8_t* const p2b2 = static_cast<uint8_t*>(peers->b2[p2]);
        uint8_t* const p1b2 = static_cast<uint8_t*>(peers->b2[p1]);
        #define L_PIPE_T4(HUB, BH0) xgmi_ar_rsag_pipe_tree4_kernel<HUB, BH0><<<grid, 256, 0, stream>>>( \
            static_cast<uint8_t*>(peers->b0[r]), static_cast<uint8_t*>(peers->b1[r]), static_cast<uint8_t*>(peers->b2[r]), \
            static_cast<uint8_t*>(peers->b0[p1]), static_cast<uint8_t*>(peers->b1[p2]), p2b2, p1b2, \
            lfl, p1fl, p2fl, seq_counter_dev, lt, \
            partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, \
            static_cast<uint4*>(out_bf16), half8, mc_h8, num_chunks, \
            b0_h_stride, b1_slot_stride, h_bf16_stride)
        if (topo.is_tree4_hub) { if (bf16_h0_base) L_PIPE_T4(true, true);  else L_PIPE_T4(true, false); }
        else                   { if (bf16_h0_base) L_PIPE_T4(false, true); else L_PIPE_T4(false, false); }
        #undef L_PIPE_T4

        out_vec_done = vec_total;
        return true;
    }

    if (!topo.cube_coord_ok) return false;

    // ------------------------------------------------------------------------
    // Case B: TP=2 Overlapped Triple-Buffered RS+AG (S=3, <=64 CTAs)
    // ------------------------------------------------------------------------
    if (tp == 2 && total_elems >= 32) {
        const int64_t vec_total = total_elems & ~15LL;
        const int64_t half8     = vec_total >> 4;
        unsigned desired = (payload_bytes >= 4194304LL) ? 64u
                         : ((payload_bytes >= 524288LL) ? 32u : 16u);
        unsigned grid = host_select_pf_grid(topo, 2, desired);
        if (grid > 64u) grid = 64u;
        if (grid == 0u) return false;

        // If 64 CTAs leaves < 16 KiB per slot on a compact ring buffer, step down to 32 CTAs
        // so every CTA still gets full 4x-unrolled micro-chunk bursts!
        size_t slot_budget = (cap_bytes / (size_t(grid) * 3ULL)) & ~size_t(255ULL);
        const size_t min_target_slot = bf16_h0_base ? 16384ULL : 32768ULL;
        if (grid > 32u && slot_budget < min_target_slot) {
            grid        = 32u;
            slot_budget = (cap_bytes / (size_t(grid) * 3ULL)) & ~size_t(255ULL);
        }

        const int64_t max_fit_u4 = bf16_h0_base ? int64_t(slot_budget / 16ULL) : int64_t(slot_budget / 32ULL);
        const int64_t max_cta_u4 = (half8 + int64_t(grid) - 1LL) / int64_t(grid);
        const int64_t mc_u4      = pipe_choose_mc_u4(max_cta_u4, max_fit_u4, 10LL, 256LL, 4096LL);
        if (mc_u4 < 16LL) return false;

        const int64_t num_chunks     = (max_cta_u4 + mc_u4 - 1LL) / mc_u4;
        const size_t  b0_slot_stride = pipe_align_up_256(size_t(mc_u4) * (bf16_h0_base ? 16ULL : 32ULL));
        const size_t  b1_slot_stride = pipe_align_up_256(size_t(mc_u4) * 16ULL);

        if (num_chunks < 2LL ||
            size_t(grid) * 3ULL * b0_slot_stride > cap_bytes ||
            size_t(grid) * 3ULL * b1_slot_stride > cap_bytes) {
            return false;
        }

        #define L_PIPE_TP2(BH0) xgmi_ar_rsag_pipe_tp2_kernel<BH0><<<grid, 256, 0, stream>>>( \
            static_cast<uint8_t*>(peers->b0[r]), static_cast<uint8_t*>(peers->b1[r]), \
            static_cast<uint8_t*>(peers->b0[p1]), static_cast<uint8_t*>(peers->b1[p1]), \
            lfl, p1fl, seq_counter_dev, lt, topo.cube_coord & 1, \
            partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, \
            static_cast<uint4*>(out_bf16), half8, mc_u4, num_chunks, b0_slot_stride, b1_slot_stride)
        if (bf16_h0_base) L_PIPE_TP2(true); else L_PIPE_TP2(false);
        #undef L_PIPE_TP2

        out_vec_done = vec_total;
        return true;
    }

    // ------------------------------------------------------------------------
    // Case C: TP=4 Hypercube / FullMesh / PCIe Pipelined RS+AG (S=4, <=48 CTAs)
    // ------------------------------------------------------------------------
    if (tp == 4 && total_elems >= 64) {
        const int64_t vec_total = total_elems & ~31LL;
        const int64_t Q8        = vec_total >> 5;
        unsigned desired = (payload_bytes >= 8388608LL && cap_bytes >= 12ULL * 1024ULL * 1024ULL) ? 48u
                         : ((payload_bytes >= 1048576LL) ? 32u : 16u);
        unsigned grid = host_select_pf_grid(topo, 4, desired);
        if (grid > 48u) grid = 48u;
        if (grid == 0u) return false;

        const size_t slot_budget = (cap_bytes / (size_t(grid) * 4ULL)) & ~size_t(255ULL);
        // Conservative exact fit across b0 (2*b0_q), b1 (q_f32), and b2 (3*q_bf16):
        const size_t  b2_q_cap   = (slot_budget / 3ULL) & ~size_t(255ULL);
        const size_t  b0_q_cap   = (slot_budget / 2ULL) & ~size_t(255ULL);
        const int64_t fit_b2     = int64_t(b2_q_cap / 16ULL);
        const int64_t fit_b0     = bf16_h0_base ? int64_t(b0_q_cap / 16ULL) : int64_t(b0_q_cap / 32ULL);
        const int64_t fit_b1     = int64_t(slot_budget / 32ULL);
        int64_t       max_fit_u4 = (fit_b2 < fit_b0) ? fit_b2 : fit_b0;
        if (fit_b1 < max_fit_u4) max_fit_u4 = fit_b1;

        const int64_t max_cta_q8 = (Q8 + int64_t(grid) - 1LL) / int64_t(grid);
        const int64_t mc_q8      = pipe_choose_mc_u4(max_cta_q8, max_fit_u4, 8LL, 256LL, 2048LL);
        if (mc_q8 < 16LL) return false;

        const int64_t num_chunks     = (max_cta_q8 + mc_q8 - 1LL) / mc_q8;
        const size_t  q_bf16_stride  = pipe_align_up_256(size_t(mc_q8) * 16ULL);
        const size_t  q_f32_stride   = pipe_align_up_256(size_t(mc_q8) * 32ULL);
        const size_t  b0_q_stride    = bf16_h0_base ? q_bf16_stride : q_f32_stride;
        const size_t  b0_slot_stride = 2ULL * b0_q_stride;
        const size_t  b1_slot_stride = q_f32_stride;
        const size_t  b2_slot_stride = 3ULL * q_bf16_stride;

        if (num_chunks < 2LL ||
            size_t(grid) * 4ULL * b0_slot_stride > cap_bytes ||
            size_t(grid) * 4ULL * b1_slot_stride > cap_bytes ||
            size_t(grid) * 4ULL * b2_slot_stride > cap_bytes) {
            return false;
        }

        #define L_PIPE_TP4(BH0) xgmi_ar_rsag_pipe_tp4_kernel<BH0><<<grid, 256, 0, stream>>>( \
            static_cast<uint8_t*>(peers->b0[r]), static_cast<uint8_t*>(peers->b1[r]), static_cast<uint8_t*>(peers->b2[r]), \
            static_cast<uint8_t*>(peers->b0[p1]), static_cast<uint8_t*>(peers->b1[p2]), \
            static_cast<uint8_t*>(peers->b2[p2]), static_cast<uint8_t*>(peers->b2[p1]), \
            lfl, p1fl, p2fl, seq_counter_dev, lt, topo.cube_coord, \
            partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, \
            static_cast<uint4*>(out_bf16), Q8, mc_q8, num_chunks, \
            b0_q_stride, b1_slot_stride, q_bf16_stride)
        if (bf16_h0_base) L_PIPE_TP4(true); else L_PIPE_TP4(false);
        #undef L_PIPE_TP4

        out_vec_done = vec_total;
        return true;
    }

    // ------------------------------------------------------------------------
    // Case D: TP=8 Hypercube / Twisted-Cube / FullMesh / PCIe (S=4, <=32 CTAs)
    // ------------------------------------------------------------------------
    if (tp == 8 && total_elems >= 128) {
        const int64_t vec_total = total_elems & ~63LL;
        const int64_t E8        = vec_total >> 6;
        unsigned desired = (payload_bytes >= 1048576LL) ? 32u : 16u;
        unsigned grid    = host_select_pf_grid(topo, 8, desired);
        if (grid > 32u) grid = 32u;
        if (grid == 0u) return false;

        const size_t slot_budget = (cap_bytes / (size_t(grid) * 4ULL)) & ~size_t(255ULL);
        // Exact conservative bound across b0 (4*e_bf16 or 4*e_f32), b1 (2*e_f32+2*e_bf16), b2 (e_f32+5*e_bf16):
        // Since e_f32 <= 2*e_bf16, b2 <= 7*e_bf16, b1 <= 6*e_bf16, b0 <= 4*e_bf16 (BF16) or 8*e_bf16 (FP32).
        const size_t  e_unit_cap = (slot_budget / (bf16_h0_base ? 7ULL : 8ULL)) & ~size_t(255ULL);
        const int64_t max_fit_u4 = int64_t(e_unit_cap / 16ULL);
        const int64_t max_cta_e8 = (E8 + int64_t(grid) - 1LL) / int64_t(grid);
        const int64_t mc_e8      = pipe_choose_mc_u4(max_cta_e8, max_fit_u4, 8LL, 128LL, 1024LL);
        if (mc_e8 < 16LL) return false;

        const int64_t num_chunks     = (max_cta_e8 + mc_e8 - 1LL) / mc_e8;
        const size_t  e_bf16_stride  = pipe_align_up_256(size_t(mc_e8) * 16ULL);
        const size_t  e_f32_stride   = pipe_align_up_256(size_t(mc_e8) * 32ULL);
        const size_t  b0_e_stride    = bf16_h0_base ? e_bf16_stride : e_f32_stride;
        const size_t  b0_slot_stride = 4ULL * b0_e_stride;
        const size_t  b1_slot_stride = 2ULL * e_f32_stride + 2ULL * e_bf16_stride;
        const size_t  b2_slot_stride = e_f32_stride + 5ULL * e_bf16_stride;

        if (num_chunks < 2LL ||
            size_t(grid) * 4ULL * b0_slot_stride > cap_bytes ||
            size_t(grid) * 4ULL * b1_slot_stride > cap_bytes ||
            size_t(grid) * 4ULL * b2_slot_stride > cap_bytes) {
            return false;
        }

        #define L_PIPE_TP8(BH0) xgmi_ar_rsag_pipe_tp8_kernel<BH0><<<grid, 256, 0, stream>>>( \
            static_cast<uint8_t*>(peers->b0[r]), static_cast<uint8_t*>(peers->b1[r]), static_cast<uint8_t*>(peers->b2[r]), \
            static_cast<uint8_t*>(peers->b0[p1]), static_cast<uint8_t*>(peers->b1[p2]), \
            static_cast<uint8_t*>(peers->b2[p3]), static_cast<uint8_t*>(peers->b2[p1]), \
            lfl, p1fl, p2fl, p3fl, seq_counter_dev, lt, topo.cube_coord, \
            partial_in, in_is_f32, static_cast<const uint16_t*>(extra_bf16), extra_before_ar, \
            static_cast<uint4*>(out_bf16), E8, mc_e8, num_chunks, \
            b0_e_stride, e_f32_stride, e_bf16_stride)
        if (bf16_h0_base) L_PIPE_TP8(true); else L_PIPE_TP8(false);
        #undef L_PIPE_TP8

        out_vec_done = vec_total;
        return true;
    }

    return false;
}

} // namespace sybila_xgmi
