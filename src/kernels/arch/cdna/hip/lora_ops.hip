// ============================================================================
// sybila_core (cdna): Wave64 Vectorized & Batched-MFMA Dynamic Multi-LoRA Kernels
//
// Optimized for CDNA2/3/4 (gfx90a / gfx942 / gfx950):
//   - Small/Mid-batch Shrink (1..8 tokens/CTA, 4-wave K-split, 1 rank/CTA):
//       * Saturates CUs even at T=1 (R CTAs) and T=64 (8*R = 256 CTAs for r=32!),
//         reuses A[r] in registers across up to 8 tokens sharing a LoRA slot,
//         NT load on A when T == 1, 1-cycle DPP wave64 sum, only 1 barrier!
//   - Large-batch Shrink (T >= 8 & MFMA grid saturates CUs):
//       * 16x16x16bf16_1k MFMA reusing both X & A across 16 tokens x 16 ranks.
//   - Small-batch Expand+Add (T < 8):
//       * 8 contiguous lanes/output-row coalesced reads along rank_s
//         (preserving [out_dim, rank_s] ABI!) + 3-cycle DPP group8 sum.
//   - Batched Expand+Add (T >= 8):
//       * 16x16x16bf16_1k MFMA (exact hi+lo BF16 split for BF16 output) and
//         16x16x4f32 MFMA (exact FP32 for F32 output), reusing B[64, rank_s]
//         across up to 16 tokens sharing a LoRA slot!
//   - Merge-on-Load (--lora-merge): vectorized uint4 (8 BF16/lane) + exact RNE BF16.
//   - 0 VGPR/SGPR spills, 0 B scratch, 100% hipGraph-capturable.
// ============================================================================

#include "kernels/api/kernel_ops.hpp"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/math_safe.cuh"
#include "kernels/core/cdna_intrinsics.cuh"

#include <cstdint>

namespace sybila::kernels::cdna {
namespace {

using Bf16x4 = short __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));

using core::bf16_to_f32;
using core::bf16_lo_to_f32;
using core::bf16_hi_to_f32;
using core::f32_to_bf16_rne;

static inline int32_t query_device_cu_count() noexcept {
    static int32_t s_cu_cache[64] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) {
        (void)hipGetLastError();
        return 64;
    }
    int32_t cus = __atomic_load_n(&s_cu_cache[dev], __ATOMIC_RELAXED);
    if (cus > 0) return cus;
    int val = 0;
    if (hipDeviceGetAttribute(&val, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && val > 0) {
        __atomic_store_n(&s_cu_cache[dev], static_cast<int32_t>(val), __ATOMIC_RELAXED);
        return static_cast<int32_t>(val);
    }
    (void)hipGetLastError();
    return 64;
}

__device__ __forceinline__ float dot_bf16x8(uint4 a, uint4 b) {
    return cdna_core::dot8_bf16_u4(a, b);
}

// 3-cycle DPP 8-lane subwarp sum (all 8 lanes in each group get exact sum, ZERO ds_bpermute!)
__device__ __forceinline__ float group8_sum_dpp(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x0B1, 0xF, 0xF, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x04E, 0xF, 0xF, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xF, 0xF, true));
    return v;
}

__device__ __forceinline__ void store_u4_as_u2_lds(uint16_t* dst, uint4 v) {
    uint2* p = reinterpret_cast<uint2*>(dst);
    p[0] = make_uint2(v.x, v.y);
    p[1] = make_uint2(v.z, v.w);
}

// ----------------------------------------------------------------------------
// 1A. Small/Mid-Batch 4-Wave K-Split Multi-Token LoRA Shrink (1 rank/CTA)
//     Grid: dim3((num_tokens + TM - 1) / TM, max_rank), Block: 256 (4 waves)
//     Reuses A[r] across up to TM tokens sharing a slot; only 1 barrier!
// ----------------------------------------------------------------------------
template <int TM, bool NT_A>
__global__ __launch_bounds__(256)
void cdna_lora_shrink_splitk_kernel(
    const uint16_t*     __restrict__ x_bf16,
    int32_t                          x_stride,
    int32_t                          x_col_offset,
    const void* const*  __restrict__ a_ptrs,
    const int32_t*      __restrict__ slot_ranks,
    const float*        __restrict__ slot_scales,
    const int32_t*      __restrict__ tok_lora_slots,
    float*              __restrict__ tmp_f32,
    int32_t                          num_tokens,
    int32_t                          in_dim,
    int32_t                          max_slots,
    int32_t                          max_rank
) {
    const int t_base = int(blockIdx.x) * TM;
    const int r      = int(blockIdx.y);
    if (r >= max_rank) return;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    int32_t  t_slot[TM];
    uint32_t rem_mask = 0u;
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int tok = t_base + i;
        int32_t sl = -1;
        if (tok < num_tokens) {
            const int32_t raw_sl = tok_lora_slots[tok];
            if (raw_sl >= 0 && raw_sl < max_slots &&
                a_ptrs[raw_sl] != nullptr && r < slot_ranks[raw_sl]) {
                sl = raw_sl;
                rem_mask |= (1u << i);
            } else if (tid == 0) {
                tmp_f32[int64_t(tok) * max_rank + r] = 0.0f;
            }
        }
        t_slot[i] = sl;
    }
    if (rem_mask == 0u) return;

    __shared__ float s_wave[4][TM];

    const bool x_vec8_ok = ((x_stride & 7) == 0) && ((x_col_offset & 7) == 0) &&
                           ((reinterpret_cast<uintptr_t>(x_bf16) & 15ULL) == 0ULL);

    while (rem_mask != 0u) {
        const int lead = __ffs(static_cast<int>(rem_mask)) - 1;
        const int32_t cur_slot = t_slot[lead];
        uint32_t cur_mask = 0u;
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            if ((rem_mask & (1u << i)) && t_slot[i] == cur_slot) cur_mask |= (1u << i);
        }
        rem_mask &= ~cur_mask;

        const uint16_t* a_row = static_cast<const uint16_t*>(a_ptrs[cur_slot]) + int64_t(r) * in_dim;
        const float     scale = slot_scales[cur_slot];
        const bool vec8 = x_vec8_ok && ((in_dim & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(a_row) & 15ULL) == 0ULL);

        float acc[TM];
        #pragma unroll
        for (int i = 0; i < TM; ++i) acc[i] = 0.0f;

        if (vec8) {
            const uint4* a_v   = reinterpret_cast<const uint4*>(a_row);
            const int    n_vec = in_dim >> 3;
            for (int k = tid; k < n_vec; k += 256) {
                const uint4 av = cdna_core::load_opt<NT_A>(a_v + k);
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    if ((cur_mask & (1u << i)) != 0u) {
                        const uint4* x_v = reinterpret_cast<const uint4*>(
                            x_bf16 + int64_t(t_base + i) * x_stride + x_col_offset);
                        acc[i] += dot_bf16x8(x_v[k], av);
                    }
                }
            }
        } else {
            for (int k = tid; k < in_dim; k += 256) {
                const float af = bf16_to_f32(a_row[k]);
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    if ((cur_mask & (1u << i)) != 0u) {
                        const uint16_t* xr = x_bf16 + int64_t(t_base + i) * x_stride + x_col_offset;
                        acc[i] = fmaf(bf16_to_f32(xr[k]), af, acc[i]);
                    }
                }
            }
        }

        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            if ((cur_mask & (1u << i)) != 0u) {
                const float ws = cdna_core::wave64_sum_dpp(acc[i]);
                if (lane == 0) s_wave[wave][i] = ws;
            }
        }
        __syncthreads();

        if (tid < TM && ((cur_mask & (1u << tid)) != 0u)) {
            const float tot = (s_wave[0][tid] + s_wave[1][tid]) +
                              (s_wave[2][tid] + s_wave[3][tid]);
            tmp_f32[int64_t(t_base + tid) * max_rank + r] = tot * scale;
        }
        if (rem_mask != 0u) __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// 1B. Large-Batch MFMA (16x16x16bf16_1k) LoRA Shrink
//     Grid: dim3((num_tokens + 15) / 16, (max_rank + 15) / 16), Block: 256 (4 waves K-split)
//     Reuses A across up to 16 tokens sharing a LoRA slot; handles mixed slots safely!
// ----------------------------------------------------------------------------
union LoraShrinkSmem {
    struct {
        uint16_t x[16][132]; // 4,224 B (8B-aligned rows, bank-conflict-free)
        uint16_t a[16][132]; // 4,224 B
    } tile;
    float red[4][16][17];    // 4,352 B (wave-split K reduction)
};

__global__ __launch_bounds__(256, 2)
void cdna_lora_shrink_mfma_kernel(
    const uint16_t*     __restrict__ x_bf16,
    int32_t                          x_stride,
    int32_t                          x_col_offset,
    const void* const*  __restrict__ a_ptrs,
    const int32_t*      __restrict__ slot_ranks,
    const float*        __restrict__ slot_scales,
    const int32_t*      __restrict__ tok_lora_slots,
    float*              __restrict__ tmp_f32,
    int32_t                          num_tokens,
    int32_t                          in_dim,
    int32_t                          max_slots,
    int32_t                          max_rank
) {
    const int t_base = int(blockIdx.x) * 16;
    const int r_base = int(blockIdx.y) * 16;
    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;

    __shared__ LoraShrinkSmem smem;
    __shared__ int32_t        s_tok_slot[16];
    __shared__ uint32_t       s_active_mask;

    if (tid < 16) {
        const int tok = t_base + tid;
        int32_t sl = -1;
        if (tok < num_tokens) {
            const int32_t raw_sl = tok_lora_slots[tok];
            if (raw_sl >= 0 && raw_sl < max_slots &&
                a_ptrs[raw_sl] != nullptr && r_base < slot_ranks[raw_sl]) {
                sl = raw_sl;
            }
        }
        s_tok_slot[tid] = sl;
    }
    __syncthreads();

    {
        const int tm  = tid >> 4;
        const int rr  = tid & 15;
        const int tok = t_base + tm;
        const int r   = r_base + rr;
        if (tok < num_tokens && r < max_rank) {
            const int32_t sl = s_tok_slot[tm];
            if (sl < 0 || r >= slot_ranks[sl]) {
                tmp_f32[int64_t(tok) * max_rank + r] = 0.0f;
            }
        }
    }

    if (tid == 0) {
        uint32_t m = 0u;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (s_tok_slot[i] >= 0) m |= (1u << i);
        }
        s_active_mask = m;
    }
    __syncthreads();

    uint32_t rem_mask = s_active_mask;
    if (rem_mask == 0u) return;

    const int ld_row = tid >> 4;
    const int ld_k8  = (tid & 15) * 8;
    const bool x_vec8_ok = ((x_stride & 7) == 0) && ((x_col_offset & 7) == 0) &&
                           ((reinterpret_cast<uintptr_t>(x_bf16) & 15ULL) == 0ULL);

    while (rem_mask != 0u) {
        const int lead = __ffs(static_cast<int>(rem_mask)) - 1;
        const int32_t cur_slot = s_tok_slot[lead];
        uint32_t cur_mask = 0u;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if ((rem_mask & (1u << i)) && s_tok_slot[i] == cur_slot) cur_mask |= (1u << i);
        }
        rem_mask &= ~cur_mask;

        const uint16_t* a_mat  = static_cast<const uint16_t*>(a_ptrs[cur_slot]);
        const int32_t   rank_s = slot_ranks[cur_slot];
        const float     scale  = slot_scales[cur_slot];
        const bool a_vec8_ok   = ((in_dim & 7) == 0) &&
                                 ((reinterpret_cast<uintptr_t>(a_mat) & 15ULL) == 0ULL);

        Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int kb = 0; kb < in_dim; kb += 128) {
            const bool full_k = (kb + 128 <= in_dim);

            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if ((cur_mask & (1u << ld_row)) != 0u) {
                const uint16_t* xr = x_bf16 + int64_t(t_base + ld_row) * x_stride + x_col_offset + kb + ld_k8;
                if (full_k && x_vec8_ok) {
                    xv = *reinterpret_cast<const uint4*>(xr);
                } else {
                    const uint16_t h0 = (kb + ld_k8 + 0 < in_dim) ? xr[0] : uint16_t(0u);
                    const uint16_t h1 = (kb + ld_k8 + 1 < in_dim) ? xr[1] : uint16_t(0u);
                    const uint16_t h2 = (kb + ld_k8 + 2 < in_dim) ? xr[2] : uint16_t(0u);
                    const uint16_t h3 = (kb + ld_k8 + 3 < in_dim) ? xr[3] : uint16_t(0u);
                    const uint16_t h4 = (kb + ld_k8 + 4 < in_dim) ? xr[4] : uint16_t(0u);
                    const uint16_t h5 = (kb + ld_k8 + 5 < in_dim) ? xr[5] : uint16_t(0u);
                    const uint16_t h6 = (kb + ld_k8 + 6 < in_dim) ? xr[6] : uint16_t(0u);
                    const uint16_t h7 = (kb + ld_k8 + 7 < in_dim) ? xr[7] : uint16_t(0u);
                    xv = make_uint4(
                        uint32_t(h0) | (uint32_t(h1) << 16),
                        uint32_t(h2) | (uint32_t(h3) << 16),
                        uint32_t(h4) | (uint32_t(h5) << 16),
                        uint32_t(h6) | (uint32_t(h7) << 16));
                }
            }
            store_u4_as_u2_lds(&smem.tile.x[ld_row][ld_k8], xv);

            uint4 av = make_uint4(0u, 0u, 0u, 0u);
            const int ar = r_base + ld_row;
            if (ar < rank_s) {
                const uint16_t* arow = a_mat + int64_t(ar) * in_dim + kb + ld_k8;
                if (full_k && a_vec8_ok) {
                    av = *reinterpret_cast<const uint4*>(arow);
                } else {
                    const uint16_t h0 = (kb + ld_k8 + 0 < in_dim) ? arow[0] : uint16_t(0u);
                    const uint16_t h1 = (kb + ld_k8 + 1 < in_dim) ? arow[1] : uint16_t(0u);
                    const uint16_t h2 = (kb + ld_k8 + 2 < in_dim) ? arow[2] : uint16_t(0u);
                    const uint16_t h3 = (kb + ld_k8 + 3 < in_dim) ? arow[3] : uint16_t(0u);
                    const uint16_t h4 = (kb + ld_k8 + 4 < in_dim) ? arow[4] : uint16_t(0u);
                    const uint16_t h5 = (kb + ld_k8 + 5 < in_dim) ? arow[5] : uint16_t(0u);
                    const uint16_t h6 = (kb + ld_k8 + 6 < in_dim) ? arow[6] : uint16_t(0u);
                    const uint16_t h7 = (kb + ld_k8 + 7 < in_dim) ? arow[7] : uint16_t(0u);
                    av = make_uint4(
                        uint32_t(h0) | (uint32_t(h1) << 16),
                        uint32_t(h2) | (uint32_t(h3) << 16),
                        uint32_t(h4) | (uint32_t(h5) << 16),
                        uint32_t(h6) | (uint32_t(h7) << 16));
                }
            }
            store_u4_as_u2_lds(&smem.tile.a[ld_row][ld_k8], av);
            __syncthreads();

            const int ks0 = wave * 32;
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                const uint2 xu = *reinterpret_cast<const uint2*>(&smem.tile.x[lcol][ks0 + ks + lgrp * 4]);
                const uint2 au = *reinterpret_cast<const uint2*>(&smem.tile.a[lcol][ks0 + ks + lgrp * 4]);
                acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                    __builtin_bit_cast(Bf16x4, xu),
                    __builtin_bit_cast(Bf16x4, au),
                    acc, 0, 0, 0);
            }
            __syncthreads();
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            smem.red[wave][lgrp * 4 + i][lcol] = acc[i];
        }
        __syncthreads();

        {
            const int tm = tid >> 4;
            const int rr = tid & 15;
            const int r  = r_base + rr;
            if (((cur_mask & (1u << tm)) != 0u) && r < rank_s && r < max_rank) {
                const float tot = (smem.red[0][tm][rr] + smem.red[1][tm][rr]) +
                                  (smem.red[2][tm][rr] + smem.red[3][tm][rr]);
                tmp_f32[int64_t(t_base + tm) * max_rank + r] = tot * scale;
            }
        }
        if (rem_mask != 0u) __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// 2A. Small-Batch (T < 8) CDNA Wave64 Coalesced LoRA Expand & In-Place Add
//     8 contiguous lanes/output row reading coalesced along rank_s
//     (preserving exact [out_dim, rank_s] layout ABI!) + 3-cycle DPP group8 sum.
// ----------------------------------------------------------------------------
template <int Y_IS_F32, bool NT_B>
__global__ __launch_bounds__(256)
void cdna_lora_expand_add_coalesced_kernel(
    const float*        __restrict__ tmp_f32,
    const void* const*  __restrict__ b_ptrs,
    const int32_t*      __restrict__ slot_ranks,
    const int32_t*      __restrict__ tok_lora_slots,
    void*               __restrict__ y_out,
    int32_t                          y_stride,
    int32_t                          y_col_offset,
    int32_t                          num_tokens,
    int32_t                          out_dim,
    int32_t                          max_slots,
    int32_t                          max_rank
) {
    const int tok = int(blockIdx.x);
    if (tok >= num_tokens) return;

    const int32_t slot = tok_lora_slots[tok];
    if (slot < 0 || slot >= max_slots) return;

    const uint16_t* b_mat  = static_cast<const uint16_t*>(b_ptrs[slot]);
    const int32_t   rank_s = slot_ranks[slot];
    if (b_mat == nullptr || rank_s <= 0) return;

    __shared__ float s_tmp[256];
    const float* t_row = tmp_f32 + int64_t(tok) * max_rank;
    const int lim_r = (rank_s < 256) ? rank_s : 256;
    for (int r = int(threadIdx.x); r < lim_r; r += 256) {
        s_tmp[r] = t_row[r];
    }
    __syncthreads();

    const int tid      = int(threadIdx.x);
    const int row_loc  = tid >> 3; // 0..31 (32 rows/block, 8 rows/wave)
    const int sub_lane = tid & 7;  // 0..7  (8 contiguous lanes along rank_s!)
    const int n        = int(blockIdx.y) * 32 + row_loc;
    if (n >= out_dim) return;

    const uint16_t* b_row = b_mat + int64_t(n) * rank_s;
    const uintptr_t b_addr = reinterpret_cast<uintptr_t>(b_row);

    float acc = 0.0f;
    if ((rank_s & 63) == 0 && (b_addr & 15ULL) == 0ULL) {
        const uint4* b4 = reinterpret_cast<const uint4*>(b_row);
        const int r_u4  = rank_s >> 3;
        for (int c = sub_lane; c < r_u4; c += 8) {
            const uint4 bv = cdna_core::load_opt<NT_B>(b4 + c);
            const int r0 = c << 3;
            const float* tp = (r0 + 8 <= lim_r) ? (s_tmp + r0) : (t_row + r0);
            acc = fmaf(tp[0], bf16_lo_to_f32(bv.x), acc);
            acc = fmaf(tp[1], bf16_hi_to_f32(bv.x), acc);
            acc = fmaf(tp[2], bf16_lo_to_f32(bv.y), acc);
            acc = fmaf(tp[3], bf16_hi_to_f32(bv.y), acc);
            acc = fmaf(tp[4], bf16_lo_to_f32(bv.z), acc);
            acc = fmaf(tp[5], bf16_hi_to_f32(bv.z), acc);
            acc = fmaf(tp[6], bf16_lo_to_f32(bv.w), acc);
            acc = fmaf(tp[7], bf16_hi_to_f32(bv.w), acc);
        }
    } else if ((rank_s & 31) == 0 && (b_addr & 7ULL) == 0ULL) {
        const uint2* b2 = reinterpret_cast<const uint2*>(b_row);
        const int r_u2  = rank_s >> 2;
        for (int c = sub_lane; c < r_u2; c += 8) {
            const uint2 bv = cdna_core::load_opt<NT_B>(b2 + c);
            const int r0 = c << 2;
            const float* tp = (r0 + 4 <= lim_r) ? (s_tmp + r0) : (t_row + r0);
            acc = fmaf(tp[0], bf16_lo_to_f32(bv.x), acc);
            acc = fmaf(tp[1], bf16_hi_to_f32(bv.x), acc);
            acc = fmaf(tp[2], bf16_lo_to_f32(bv.y), acc);
            acc = fmaf(tp[3], bf16_hi_to_f32(bv.y), acc);
        }
    } else if ((rank_s & 15) == 0 && (b_addr & 3ULL) == 0ULL) {
        const uint32_t* b1 = reinterpret_cast<const uint32_t*>(b_row);
        const int r_u1 = rank_s >> 1;
        for (int c = sub_lane; c < r_u1; c += 8) {
            const uint32_t bv = cdna_core::load_opt<NT_B>(b1 + c);
            const int r0 = c << 1;
            const float* tp = (r0 + 2 <= lim_r) ? (s_tmp + r0) : (t_row + r0);
            acc = fmaf(tp[0], bf16_lo_to_f32(bv), acc);
            acc = fmaf(tp[1], bf16_hi_to_f32(bv), acc);
        }
    } else {
        int r = sub_lane;
        for (; r < lim_r; r += 8) {
            acc = fmaf(s_tmp[r], bf16_to_f32(b_row[r]), acc);
        }
        for (; r < rank_s; r += 8) {
            acc = fmaf(t_row[r], bf16_to_f32(b_row[r]), acc);
        }
    }

    const float sum = group8_sum_dpp(acc);
    if (sub_lane == 0) {
        const int64_t out_idx = int64_t(tok) * y_stride + y_col_offset + n;
        if constexpr (Y_IS_F32) {
            static_cast<float*>(y_out)[out_idx] += sum;
        } else {
            uint16_t* y_bf16 = static_cast<uint16_t*>(y_out);
            y_bf16[out_idx] = f32_to_bf16_rne(bf16_to_f32(y_bf16[out_idx]) + sum);
        }
    }
}

// ----------------------------------------------------------------------------
// 2B. Batched (T >= 8) MFMA LoRA Expand & In-Place Add
//     Grid: dim3((num_tokens + 15) / 16, (out_dim + 63) / 64), Block: 256 (4 waves)
//     - Y_IS_F32 == 0: 16x16x16bf16_1k MFMA with exact hi+lo BF16 split (~16-bit mantissa)
//     - Y_IS_F32 == 1: 16x16x4f32 MFMA (exact 24-bit FP32 accumulation)
//     Reuses B[64, rank_s] across up to 16 tokens sharing a LoRA slot (16x less HBM)!
// ----------------------------------------------------------------------------
union LoraExpandSmem {
    struct {
        alignas(8) uint16_t thi[16][20]; // 640 B
        alignas(8) uint16_t tlo[16][20]; // 640 B
        alignas(8) uint16_t b16[64][20]; // 2,560 B -> 3,840 B total
    } bf;
    struct {
        float tf32[16][17];              // 1,088 B
        float bf32[64][17];              // 4,352 B -> 5,440 B total
    } f32;
};

template <int Y_IS_F32>
__global__ __launch_bounds__(256, 2)
void cdna_lora_expand_add_mfma_kernel(
    const float*        __restrict__ tmp_f32,
    const void* const*  __restrict__ b_ptrs,
    const int32_t*      __restrict__ slot_ranks,
    const int32_t*      __restrict__ tok_lora_slots,
    void*               __restrict__ y_out,
    int32_t                          y_stride,
    int32_t                          y_col_offset,
    int32_t                          num_tokens,
    int32_t                          out_dim,
    int32_t                          max_slots,
    int32_t                          max_rank
) {
    const int t_base = int(blockIdx.x) * 16;
    const int n_base = int(blockIdx.y) * 64;
    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;

    __shared__ int32_t        s_tok_slot[16];
    __shared__ uint32_t       s_active_mask;
    __shared__ LoraExpandSmem smem;

    if (tid < 16) {
        const int tok = t_base + tid;
        int32_t sl = -1;
        if (tok < num_tokens) {
            const int32_t raw_sl = tok_lora_slots[tok];
            if (raw_sl >= 0 && raw_sl < max_slots &&
                b_ptrs[raw_sl] != nullptr && slot_ranks[raw_sl] > 0) {
                sl = raw_sl;
            }
        }
        s_tok_slot[tid] = sl;
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t m = 0u;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (s_tok_slot[i] >= 0) m |= (1u << i);
        }
        s_active_mask = m;
    }
    __syncthreads();

    uint32_t rem_mask = s_active_mask;
    if (rem_mask == 0u) return;

    const int tm_ld  = tid >> 4;
    const int tr_ld  = tid & 15;
    const int bn_ld  = tid >> 2;
    const int bk4_ld = (tid & 3) * 4;

    while (rem_mask != 0u) {
        const int lead = __ffs(static_cast<int>(rem_mask)) - 1;
        const int32_t cur_slot = s_tok_slot[lead];
        uint32_t cur_mask = 0u;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if ((rem_mask & (1u << i)) && s_tok_slot[i] == cur_slot) cur_mask |= (1u << i);
        }
        rem_mask &= ~cur_mask;

        const uint16_t* b_mat  = static_cast<const uint16_t*>(b_ptrs[cur_slot]);
        const int32_t   rank_s = slot_ranks[cur_slot];
        const bool b_vec4_ok   = ((rank_s & 3) == 0) &&
                                 ((reinterpret_cast<uintptr_t>(b_mat) & 7ULL) == 0ULL);

        Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int rk = 0; rk < rank_s; rk += 16) {
            const float tv = (((cur_mask & (1u << tm_ld)) != 0u) && (rk + tr_ld < rank_s))
                ? tmp_f32[int64_t(t_base + tm_ld) * max_rank + rk + tr_ld]
                : 0.0f;
            if constexpr (Y_IS_F32) {
                smem.f32.tf32[tm_ld][tr_ld] = tv;
            } else {
                const uint16_t thi = f32_to_bf16_rne(tv);
                const uint16_t tlo = f32_to_bf16_rne(tv - bf16_to_f32(thi));
                smem.bf.thi[tm_ld][tr_ld] = thi;
                smem.bf.tlo[tm_ld][tr_ld] = tlo;
            }

            uint2 bv = make_uint2(0u, 0u);
            const int n_row = n_base + bn_ld;
            if (n_row < out_dim) {
                const uint16_t* brow = b_mat + int64_t(n_row) * rank_s + rk + bk4_ld;
                if (b_vec4_ok && (rk + bk4_ld + 4 <= rank_s)) {
                    bv = *reinterpret_cast<const uint2*>(brow);
                } else {
                    const uint16_t h0 = (rk + bk4_ld + 0 < rank_s) ? brow[0] : uint16_t(0u);
                    const uint16_t h1 = (rk + bk4_ld + 1 < rank_s) ? brow[1] : uint16_t(0u);
                    const uint16_t h2 = (rk + bk4_ld + 2 < rank_s) ? brow[2] : uint16_t(0u);
                    const uint16_t h3 = (rk + bk4_ld + 3 < rank_s) ? brow[3] : uint16_t(0u);
                    bv = make_uint2(uint32_t(h0) | (uint32_t(h1) << 16),
                                    uint32_t(h2) | (uint32_t(h3) << 16));
                }
            }
            if constexpr (Y_IS_F32) {
                smem.f32.bf32[bn_ld][bk4_ld + 0] = bf16_lo_to_f32(bv.x);
                smem.f32.bf32[bn_ld][bk4_ld + 1] = bf16_hi_to_f32(bv.x);
                smem.f32.bf32[bn_ld][bk4_ld + 2] = bf16_lo_to_f32(bv.y);
                smem.f32.bf32[bn_ld][bk4_ld + 3] = bf16_hi_to_f32(bv.y);
            } else {
                *reinterpret_cast<uint2*>(&smem.bf.b16[bn_ld][bk4_ld]) = bv;
            }
            __syncthreads();

            if constexpr (Y_IS_F32) {
                #pragma unroll
                for (int ks = 0; ks < 16; ks += 4) {
                    acc = __builtin_amdgcn_mfma_f32_16x16x4f32(
                        smem.f32.tf32[lcol][ks + lgrp],
                        smem.f32.bf32[wave * 16 + lcol][ks + lgrp],
                        acc, 0, 0, 0);
                }
            } else {
                const uint2 ahi = *reinterpret_cast<const uint2*>(&smem.bf.thi[lcol][lgrp * 4]);
                const uint2 alo = *reinterpret_cast<const uint2*>(&smem.bf.tlo[lcol][lgrp * 4]);
                const uint2 bu  = *reinterpret_cast<const uint2*>(&smem.bf.b16[wave * 16 + lcol][lgrp * 4]);
                const Bf16x4 bv_m = __builtin_bit_cast(Bf16x4, bu);
                acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(__builtin_bit_cast(Bf16x4, ahi), bv_m, acc, 0, 0, 0);
                acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(__builtin_bit_cast(Bf16x4, alo), bv_m, acc, 0, 0, 0);
            }
            __syncthreads();
        }

        const int col = n_base + wave * 16 + lcol;
        if (col < out_dim) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int tm = lgrp * 4 + r;
                if ((cur_mask & (1u << tm)) != 0u) {
                    const int64_t out_idx = int64_t(t_base + tm) * y_stride + y_col_offset + col;
                    if constexpr (Y_IS_F32) {
                        static_cast<float*>(y_out)[out_idx] += acc[r];
                    } else {
                        uint16_t* y_bf16 = static_cast<uint16_t*>(y_out);
                        y_bf16[out_idx] = f32_to_bf16_rne(bf16_to_f32(y_bf16[out_idx]) + acc[r]);
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3. CDNA Vectorized Merge-on-Load Kernel (--lora-merge, uint4 + RNE BF16)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void cdna_lora_merge_bf16_vec8_kernel(
    uint4*          __restrict__ w_bf16,
    const uint4*    __restrict__ a_bf16,
    const uint16_t* __restrict__ b_bf16,
    int32_t                      out_dim,
    int32_t                      in_dim8,
    int32_t                      rank,
    float                        scale
) {
    const int n = int(blockIdx.y);
    if (n >= out_dim) return;

    __shared__ float s_b[256];
    const uint16_t* b_row = b_bf16 + int64_t(n) * rank;
    const int tid = int(threadIdx.x);
    const int k8  = int(blockIdx.x) * 256 + tid;
    const bool active = (k8 < in_dim8);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int r0 = 0; r0 < rank; r0 += 256) {
        const int r_cnt = ((rank - r0) < 256) ? (rank - r0) : 256;
        if (tid < r_cnt) {
            s_b[tid] = bf16_to_f32(b_row[r0 + tid]) * scale;
        }
        __syncthreads();

        if (active) {
            for (int ri = 0; ri < r_cnt; ++ri) {
                const float bs = s_b[ri];
                const uint4 av = a_bf16[int64_t(r0 + ri) * in_dim8 + k8];
                acc[0] = fmaf(bs, bf16_lo_to_f32(av.x), acc[0]);
                acc[1] = fmaf(bs, bf16_hi_to_f32(av.x), acc[1]);
                acc[2] = fmaf(bs, bf16_lo_to_f32(av.y), acc[2]);
                acc[3] = fmaf(bs, bf16_hi_to_f32(av.y), acc[3]);
                acc[4] = fmaf(bs, bf16_lo_to_f32(av.z), acc[4]);
                acc[5] = fmaf(bs, bf16_hi_to_f32(av.z), acc[5]);
                acc[6] = fmaf(bs, bf16_lo_to_f32(av.w), acc[6]);
                acc[7] = fmaf(bs, bf16_hi_to_f32(av.w), acc[7]);
            }
        }
        __syncthreads();
    }

    if (active) {
        const int64_t idx = int64_t(n) * in_dim8 + k8;
        float wf[8];
        cdna_core::unpack_u4_bf16_to_f32(w_bf16[idx], wf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) wf[i] += acc[i];
        w_bf16[idx] = cdna_core::pack_f32_to_u4_bf16(wf);
    }
}

__global__ __launch_bounds__(256)
void cdna_lora_merge_bf16_scalar_kernel(
    uint16_t*       __restrict__ w_bf16,
    const uint16_t* __restrict__ a_bf16,
    const uint16_t* __restrict__ b_bf16,
    int32_t                      out_dim,
    int32_t                      in_dim,
    int32_t                      rank,
    float                        scale
) {
    const int n = int(blockIdx.y);
    if (n >= out_dim) return;

    __shared__ float s_b[256];
    const uint16_t* b_row = b_bf16 + int64_t(n) * rank;
    const int tid = int(threadIdx.x);
    const int k   = int(blockIdx.x) * 256 + tid;
    const bool active = (k < in_dim);

    float acc = 0.0f;
    for (int r0 = 0; r0 < rank; r0 += 256) {
        const int r_cnt = ((rank - r0) < 256) ? (rank - r0) : 256;
        if (tid < r_cnt) s_b[tid] = bf16_to_f32(b_row[r0 + tid]) * scale;
        __syncthreads();
        if (active) {
            for (int ri = 0; ri < r_cnt; ++ri) {
                acc = fmaf(s_b[ri], bf16_to_f32(a_bf16[int64_t(r0 + ri) * in_dim + k]), acc);
            }
        }
        __syncthreads();
    }

    if (active) {
        const int64_t idx = int64_t(n) * in_dim + k;
        w_bf16[idx] = f32_to_bf16_rne(bf16_to_f32(w_bf16[idx]) + acc);
    }
}

} // namespace

void sybila_lora_shrink_bf16(
    const void*        x_bf16,
    int32_t            x_stride,
    int32_t            x_col_offset,
    const void* const* a_ptrs_dev,
    const int32_t*     slot_ranks_dev,
    const float*       slot_scales_dev,
    const int32_t*     tok_lora_slots_dev,
    float*             tmp_f32,
    int32_t            num_tokens,
    int32_t            in_dim,
    int32_t            max_slots,
    int32_t            max_rank,
    hipStream_t        stream
) {
    if (num_tokens <= 0 || in_dim <= 0 || max_slots <= 0 || max_rank <= 0 ||
        x_bf16 == nullptr || a_ptrs_dev == nullptr || slot_ranks_dev == nullptr ||
        slot_scales_dev == nullptr || tok_lora_slots_dev == nullptr || tmp_f32 == nullptr) {
        return;
    }

    const int32_t cu_count  = query_device_cu_count();
    const int32_t mfma_ctas = ((num_tokens + 15) / 16) * ((max_rank + 15) / 16);
    const int32_t min_mfma  = (cu_count / 3 > 16) ? (cu_count / 3) : 16;

    if (num_tokens >= 8 && mfma_ctas >= min_mfma) {
        const dim3 grid(static_cast<unsigned>((num_tokens + 15) / 16),
                        static_cast<unsigned>((max_rank + 15) / 16));
        cdna_lora_shrink_mfma_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), x_stride, x_col_offset,
            a_ptrs_dev, slot_ranks_dev, slot_scales_dev, tok_lora_slots_dev,
            tmp_f32, num_tokens, in_dim, max_slots, max_rank);
        return;
    }

    if (num_tokens == 1) {
        const dim3 grid(1u, static_cast<unsigned>(max_rank));
        cdna_lora_shrink_splitk_kernel<1, true><<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), x_stride, x_col_offset,
            a_ptrs_dev, slot_ranks_dev, slot_scales_dev, tok_lora_slots_dev,
            tmp_f32, num_tokens, in_dim, max_slots, max_rank);
    } else if (num_tokens <= 4) {
        const dim3 grid(1u, static_cast<unsigned>(max_rank));
        cdna_lora_shrink_splitk_kernel<4, false><<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), x_stride, x_col_offset,
            a_ptrs_dev, slot_ranks_dev, slot_scales_dev, tok_lora_slots_dev,
            tmp_f32, num_tokens, in_dim, max_slots, max_rank);
    } else {
        const dim3 grid(static_cast<unsigned>((num_tokens + 7) / 8),
                        static_cast<unsigned>(max_rank));
        cdna_lora_shrink_splitk_kernel<8, false><<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), x_stride, x_col_offset,
            a_ptrs_dev, slot_ranks_dev, slot_scales_dev, tok_lora_slots_dev,
            tmp_f32, num_tokens, in_dim, max_slots, max_rank);
    }
}

void sybila_lora_expand_add_bf16(
    const float*       tmp_f32,
    const void* const* b_ptrs_dev,
    const int32_t*     slot_ranks_dev,
    const int32_t*     tok_lora_slots_dev,
    void*              y_out,
    int32_t            y_stride,
    int32_t            y_col_offset,
    int32_t            num_tokens,
    int32_t            out_dim,
    int32_t            max_slots,
    int32_t            max_rank,
    int32_t            y_is_f32,
    hipStream_t        stream
) {
    if (num_tokens <= 0 || out_dim <= 0 || max_slots <= 0 || max_rank <= 0 ||
        tmp_f32 == nullptr || b_ptrs_dev == nullptr || slot_ranks_dev == nullptr ||
        tok_lora_slots_dev == nullptr || y_out == nullptr) {
        return;
    }

    if (num_tokens >= 8) {
        const dim3 grid(static_cast<unsigned>((num_tokens + 15) / 16),
                        static_cast<unsigned>((out_dim + 63) / 64));
        if (y_is_f32) {
            cdna_lora_expand_add_mfma_kernel<1><<<grid, 256, 0, stream>>>(
                tmp_f32, b_ptrs_dev, slot_ranks_dev, tok_lora_slots_dev,
                y_out, y_stride, y_col_offset, num_tokens, out_dim, max_slots, max_rank);
        } else {
            cdna_lora_expand_add_mfma_kernel<0><<<grid, 256, 0, stream>>>(
                tmp_f32, b_ptrs_dev, slot_ranks_dev, tok_lora_slots_dev,
                y_out, y_stride, y_col_offset, num_tokens, out_dim, max_slots, max_rank);
        }
        return;
    }

    const dim3 grid(static_cast<unsigned>(num_tokens),
                    static_cast<unsigned>((out_dim + 31) / 32));
    if (y_is_f32) {
        if (num_tokens == 1) {
            cdna_lora_expand_add_coalesced_kernel<1, true><<<grid, 256, 0, stream>>>(
                tmp_f32, b_ptrs_dev, slot_ranks_dev, tok_lora_slots_dev,
                y_out, y_stride, y_col_offset, num_tokens, out_dim, max_slots, max_rank);
        } else {
            cdna_lora_expand_add_coalesced_kernel<1, false><<<grid, 256, 0, stream>>>(
                tmp_f32, b_ptrs_dev, slot_ranks_dev, tok_lora_slots_dev,
                y_out, y_stride, y_col_offset, num_tokens, out_dim, max_slots, max_rank);
        }
    } else {
        if (num_tokens == 1) {
            cdna_lora_expand_add_coalesced_kernel<0, true><<<grid, 256, 0, stream>>>(
                tmp_f32, b_ptrs_dev, slot_ranks_dev, tok_lora_slots_dev,
                y_out, y_stride, y_col_offset, num_tokens, out_dim, max_slots, max_rank);
        } else {
            cdna_lora_expand_add_coalesced_kernel<0, false><<<grid, 256, 0, stream>>>(
                tmp_f32, b_ptrs_dev, slot_ranks_dev, tok_lora_slots_dev,
                y_out, y_stride, y_col_offset, num_tokens, out_dim, max_slots, max_rank);
        }
    }
}

void sybila_lora_merge_bf16(
    void*       w_bf16,
    const void* a_bf16,
    const void* b_bf16,
    int32_t     out_dim,
    int32_t     in_dim,
    int32_t     rank,
    float       scale,
    hipStream_t stream
) {
    if (out_dim <= 0 || in_dim <= 0 || rank <= 0 ||
        w_bf16 == nullptr || a_bf16 == nullptr || b_bf16 == nullptr) {
        return;
    }
    const bool vec8 = ((in_dim & 7) == 0) &&
                      (((reinterpret_cast<uintptr_t>(w_bf16) |
                         reinterpret_cast<uintptr_t>(a_bf16)) & 15ULL) == 0ULL);
    if (vec8) {
        const int32_t in_dim8 = in_dim >> 3;
        const dim3 grid(static_cast<unsigned>((in_dim8 + 255) / 256),
                        static_cast<unsigned>(out_dim));
        cdna_lora_merge_bf16_vec8_kernel<<<grid, 256, 0, stream>>>(
            static_cast<uint4*>(w_bf16),
            static_cast<const uint4*>(a_bf16),
            static_cast<const uint16_t*>(b_bf16),
            out_dim, in_dim8, rank, scale);
    } else {
        const dim3 grid(static_cast<unsigned>((in_dim + 255) / 256),
                        static_cast<unsigned>(out_dim));
        cdna_lora_merge_bf16_scalar_kernel<<<grid, 256, 0, stream>>>(
            static_cast<uint16_t*>(w_bf16),
            static_cast<const uint16_t*>(a_bf16),
            static_cast<const uint16_t*>(b_bf16),
            out_dim, in_dim, rank, scale);
    }
}

} // namespace sybila::kernels::cdna
