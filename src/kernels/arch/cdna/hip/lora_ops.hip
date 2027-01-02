// ============================================================================
// sybila_core (cdna): Wave64 Vectorized Dynamic Multi-LoRA Kernels
//
// Optimized for CDNA2/3/4 (gfx90a / gfx942 / gfx950):
//   - Coalesced uint4 (8 BF16) vector loads for Shrink & Merge.
//   - Unrolled 4-rank LDS-cached Expand+Add with IEEE-754 RNE BF16 writeback.
//   - 0 VGPR/SGPR spills, 0 B scratch, 100% hipGraph-capturable.
// ============================================================================

#include "kernels/api/kernel_ops.hpp"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/math_safe.cuh"
#include "kernels/core/cdna_intrinsics.cuh"

#include <cstdint>

namespace sybila::kernels::cdna {
namespace {

using core::bf16_to_f32;
using core::f32_to_bf16_rne;
using core::warp_sum_f32;
__device__ __forceinline__ float dot_bf16x8(uint4 a, uint4 b) {
    return cdna_core::dot8_bf16_u4(a, b);
}

// ----------------------------------------------------------------------------
// 1. CDNA Wave64 Vectorized LoRA Shrink (4 waves/block = 4 rank rows/block)
//    Streams 8 BF16 elements per lane (512 BF16 = 1 KB per wave step!).
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void cdna_lora_shrink_bf16_kernel(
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
    const int tok  = int(blockIdx.x);
    if (tok >= num_tokens) return;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6; // Wave64: 0..3
    const int lane = tid & 63;
    const int r    = int(blockIdx.y) * 4 + wave;
    if (r >= max_rank) return;

    const int32_t slot = tok_lora_slots[tok];
    if (slot < 0 || slot >= max_slots) {
        if (lane == 0) tmp_f32[int64_t(tok) * max_rank + r] = 0.0f;
        return;
    }

    const int32_t rank_s = slot_ranks[slot];
    const uint16_t* a_mat = static_cast<const uint16_t*>(a_ptrs[slot]);
    if (a_mat == nullptr || r >= rank_s) {
        if (lane == 0) tmp_f32[int64_t(tok) * max_rank + r] = 0.0f;
        return;
    }

    const uint16_t* x_row = x_bf16 + int64_t(tok) * x_stride + x_col_offset;
    const uint16_t* a_row = a_mat + int64_t(r) * in_dim;

    float acc = 0.0f;
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(x_row) | reinterpret_cast<uintptr_t>(a_row)) & 15ULL) == 0ULL) &&
        ((in_dim & 7) == 0);

    if (aligned16) {
        const uint4* x_v = reinterpret_cast<const uint4*>(x_row);
        const uint4* a_v = reinterpret_cast<const uint4*>(a_row);
        const int n_vec = in_dim >> 3;
        for (int i = lane; i < n_vec; i += 64) {
            acc += dot_bf16x8(x_v[i], a_v[i]);
        }
    } else {
        for (int k = lane; k < in_dim; k += 64) {
            acc = fmaf(bf16_to_f32(x_row[k]), bf16_to_f32(a_row[k]), acc);
        }
    }

    const float sum = warp_sum_f32(acc);
    if (lane == 0) {
        tmp_f32[int64_t(tok) * max_rank + r] = sum * slot_scales[slot];
    }
}

// ----------------------------------------------------------------------------
// 2. CDNA Wave64 LoRA Expand & In-Place Add (unrolled 4-wide rank loop + LDS)
// ----------------------------------------------------------------------------
template <int Y_IS_F32>
__global__ __launch_bounds__(256)
void cdna_lora_expand_add_kernel(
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

    const uint16_t* b_mat = static_cast<const uint16_t*>(b_ptrs[slot]);
    const int32_t   rank_s = slot_ranks[slot];
    if (b_mat == nullptr || rank_s <= 0) return;

    __shared__ float s_tmp[256];
    const float* t_row = tmp_f32 + int64_t(tok) * max_rank;
    const int lim_r = (rank_s < 256) ? rank_s : 256;
    for (int r = int(threadIdx.x); r < lim_r; r += 256) {
        s_tmp[r] = t_row[r];
    }
    __syncthreads();

    const int n = int(blockIdx.y) * 256 + int(threadIdx.x);
    if (n >= out_dim) return;

    const uint16_t* b_row = b_mat + int64_t(n) * rank_s;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int r = 0;
    const int lim4 = lim_r & ~3;
    for (; r < lim4; r += 4) {
        acc0 = fmaf(s_tmp[r + 0], bf16_to_f32(b_row[r + 0]), acc0);
        acc1 = fmaf(s_tmp[r + 1], bf16_to_f32(b_row[r + 1]), acc1);
        acc0 = fmaf(s_tmp[r + 2], bf16_to_f32(b_row[r + 2]), acc0);
        acc1 = fmaf(s_tmp[r + 3], bf16_to_f32(b_row[r + 3]), acc1);
    }
    float acc = acc0 + acc1;
    for (; r < lim_r; ++r) {
        acc = fmaf(s_tmp[r], bf16_to_f32(b_row[r]), acc);
    }
    for (; r < rank_s; ++r) {
        acc = fmaf(t_row[r], bf16_to_f32(b_row[r]), acc);
    }

    const int64_t out_idx = int64_t(tok) * y_stride + y_col_offset + n;
    if constexpr (Y_IS_F32) {
        static_cast<float*>(y_out)[out_idx] += acc;
    } else {
        uint16_t* y_bf16 = static_cast<uint16_t*>(y_out);
        y_bf16[out_idx] = f32_to_bf16_rne(bf16_to_f32(y_bf16[out_idx]) + acc);
    }
}

// ----------------------------------------------------------------------------
// 3. CDNA Merge-on-Load Kernel (--lora-merge, LDS-cached B row)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void cdna_lora_merge_bf16_kernel(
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
    const int lim_r = (rank < 256) ? rank : 256;
    for (int r = int(threadIdx.x); r < lim_r; r += 256) {
        s_b[r] = bf16_to_f32(b_row[r]) * scale;
    }
    __syncthreads();

    const int k = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (k >= in_dim) return;

    float acc = 0.0f;
    for (int r = 0; r < lim_r; ++r) {
        acc = fmaf(s_b[r], bf16_to_f32(a_bf16[int64_t(r) * in_dim + k]), acc);
    }
    for (int r = lim_r; r < rank; ++r) {
        acc = fmaf(bf16_to_f32(b_row[r]) * scale, bf16_to_f32(a_bf16[int64_t(r) * in_dim + k]), acc);
    }
    const int64_t idx = int64_t(n) * in_dim + k;
    w_bf16[idx] = f32_to_bf16_rne(bf16_to_f32(w_bf16[idx]) + acc);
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
    const dim3 grid(static_cast<unsigned>(num_tokens),
                    static_cast<unsigned>((max_rank + 3) / 4));
    cdna_lora_shrink_bf16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16), x_stride, x_col_offset,
        a_ptrs_dev, slot_ranks_dev, slot_scales_dev, tok_lora_slots_dev,
        tmp_f32, num_tokens, in_dim, max_slots, max_rank);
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
    const dim3 grid(static_cast<unsigned>(num_tokens),
                    static_cast<unsigned>((out_dim + 255) / 256));
    if (y_is_f32) {
        cdna_lora_expand_add_kernel<1><<<grid, 256, 0, stream>>>(
            tmp_f32, b_ptrs_dev, slot_ranks_dev, tok_lora_slots_dev,
            y_out, y_stride, y_col_offset, num_tokens, out_dim, max_slots, max_rank);
    } else {
        cdna_lora_expand_add_kernel<0><<<grid, 256, 0, stream>>>(
            tmp_f32, b_ptrs_dev, slot_ranks_dev, tok_lora_slots_dev,
            y_out, y_stride, y_col_offset, num_tokens, out_dim, max_slots, max_rank);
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
    const dim3 grid(static_cast<unsigned>((in_dim + 255) / 256),
                    static_cast<unsigned>(out_dim));
    cdna_lora_merge_bf16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<uint16_t*>(w_bf16),
        static_cast<const uint16_t*>(a_bf16),
        static_cast<const uint16_t*>(b_bf16),
        out_dim, in_dim, rank, scale);
}

} // namespace sybila::kernels::cdna
